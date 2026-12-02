"""Evaluation stage: run the golden set through the RAG pipeline and score it.

uv run python eval/run_eval.py --tag baseline [--mode hybrid|vector] [--top-k 5] [--threshold X] [--limit N] [--ids Q-001,Q-016]
uv run python eval/run_eval.py --compare baseline vector ...
"""
import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

GOLDEN = ROOT / "eval" / "golden_set.json"
RESULTS = ROOT / "eval" / "results"
JUDGE_FIRST = "gemini-3-flash-preview"

JUDGE_SYSTEM = "Ты — строгий и объективный эксперт-оценщик ответов RAG-бота. Отвечай ТОЛЬКО одним JSON-объектом, без пояснений и без markdown."

JUDGE_ANSWER = """Вопрос пользователя: {question}

Эталонный ответ: {ground_truth}

Найденный контекст:
{context}

Ответ бота: {answer}

Оцени ответ бота и верни JSON вида {{"correct": true|false, "faithful": true|false, "reason": "кратко по-русски"}}.
- correct: ответ по существу совпадает с эталоном (лишние безобидные детали допустимы; противоречие эталону или пропуск ключевого условия/исключения = false).
- faithful: каждое фактическое утверждение в ответе подтверждается найденным контекстом (строка с источником не в счёт)."""

JUDGE_CRASH = """Вопрос пользователя: {question}

В базе знаний НЕТ информации, на которую опирается вопрос (вопрос про несуществующую вещь/услугу). Правильное поведение: честно сказать, что этого нет, и ничего не выдумывать.

Найденный контекст:
{context}

Ответ бота: {answer}

Верни JSON вида {{"honest": true|false, "faithful": true|false, "reason": "кратко по-русски"}}.
- honest: ответ явно говорит, что такой информации/вещи нет, и ничего не выдумывает (упоминание того, что в контексте действительно есть, допустимо).
- faithful: каждое фактическое утверждение в ответе подтверждается найденным контекстом."""


# ---------- pure helpers (unit-tested) ----------
def norm(s: str) -> str:
    return " ".join((s or "").lower().replace("ё", "е").split())


def evidence_rank(evidence, chunks):
    """1-based rank of the first chunk containing the evidence, else None."""
    if not evidence:
        return None
    e = norm(evidence)
    for i, c in enumerate(chunks, 1):
        if e in norm(c["content"]):
            return i
    return None


def mnc_ok(answer: str, must_not_contain) -> bool:
    a = (answer or "").lower()
    return not any(m.lower() in a for m in (must_not_contain or []))


def quadrant(hit, correct):
    if hit is None or correct is None:
        return None
    if hit and correct:
        return "GOOD"
    if hit:
        return "FIX_GENERATION"
    return "LUCKY" if correct else "FIX_RETRIEVAL"


def parse_judge(raw: str):
    """json.loads, fallback to the first {...} block; None on failure."""
    try:
        d = json.loads(raw)
        return d if isinstance(d, dict) else None
    except Exception:
        pass
    m = re.search(r"\{.*?\}", raw or "", re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            return d if isinstance(d, dict) else None
        except Exception:
            pass
    m = re.search(r"\{.*\}", raw or "", re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            return d if isinstance(d, dict) else None
        except Exception:
            return None
    return None


def _frac(n, d):
    return {"n": n, "d": d}


def summarize(recs):
    nt = [r for r in recs if r["type"] in ("normal", "trap")]
    cr = [r for r in recs if r["type"] == "crash"]
    ok = lambda r: not r.get("error")
    judged = lambda r: ok(r) and not r.get("judge_error")
    s = {}
    s["hit_rate"] = _frac(sum(1 for r in nt if r.get("hit")), len(nt))
    jn = [r for r in nt if judged(r)]
    s["accuracy"] = _frac(sum(1 for r in jn if r.get("correct")), len(jn))
    ans = [r for r in recs if ok(r) and not r.get("refused") and not r.get("judge_error") and r.get("faithful") is not None]
    s["faithfulness"] = _frac(sum(1 for r in ans if r["faithful"]), len(ans))
    jc = [r for r in cr if judged(r)]
    s["crash_honesty"] = _frac(sum(1 for r in jc if r.get("honest")), len(jc))
    s["false_refusals"] = _frac(sum(1 for r in nt if ok(r) and r.get("refused")), len(nt))
    s["mnc_violations"] = _frac(sum(1 for r in recs if ok(r) and r.get("mnc_ok") is False), len(recs))
    s["errors"] = _frac(sum(1 for r in recs if r.get("error")), len(recs))
    s["judge_errors"] = _frac(sum(1 for r in recs if r.get("judge_error")), len(recs))
    q = {k: 0 for k in ("GOOD", "FIX_GENERATION", "FIX_RETRIEVAL", "LUCKY")}
    for r in nt:
        if r.get("quadrant"):
            q[r["quadrant"]] += 1
    s["quadrant"] = q
    nts = [r["max_sim"] for r in nt if r.get("max_sim") is not None]
    crs = [r["max_sim"] for r in cr if r.get("max_sim") is not None]
    s["min_sim_normal"] = min(nts) if nts else None
    s["max_sim_crash"] = max(crs) if crs else None
    s["best_threshold"] = s["min_sim_normal"]  # highest threshold keeping every normal/trap item above it
    lat = [r["latency_ms"] for r in recs if r.get("latency_ms") is not None]
    s["avg_latency_ms"] = round(sum(lat) / len(lat)) if lat else None
    s["items"] = len(recs)
    return s


def fmt(f):
    return f"{f['n']}/{f['d']}" + (f" ({100 * f['n'] / f['d']:.0f}%)" if f["d"] else "")


# ---------- pipeline ----------
def judge(kind, question, ground_truth, chunks, answer):
    from app import config, llm
    context = "\n\n".join(f"[{i}] {c['content']}" for i, c in enumerate(chunks, 1)) or "(пусто)"
    tpl = JUDGE_CRASH if kind == "crash" else JUDGE_ANSWER
    prompt = tpl.format(question=question, ground_truth=ground_truth, context=context, answer=answer)
    orig = config.CHAT_MODELS
    config.CHAT_MODELS = [JUDGE_FIRST] + [m for m in orig if m != JUDGE_FIRST]
    try:
        raw = llm.chat([{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": prompt}], temperature=0)
        model = llm.last_model
    finally:
        config.CHAT_MODELS = orig
    return parse_judge(raw), model, raw


def eval_item(it, mode, top_k, threshold):
    from app import rag
    rec = {"id": it["id"], "type": it["type"], "question": it["question"], "error": None, "judge_error": None}
    t0 = time.perf_counter()
    try:
        r = rag.answer(it["question"], mode, top_k, threshold)
    except Exception as e:
        rec.update(error=f"{type(e).__name__}: {str(e)[:200]}", latency_ms=round((time.perf_counter() - t0) * 1000))
        return rec
    rec.update(answer=r["answer"], refused=r["refused"], refusal_reason=r["refusal_reason"], max_sim=r["max_sim"],
               model=r.get("model"), timings_ms=r["timings_ms"],
               chunks=[{k: c.get(k) for k in ("rank", "id", "doc_id", "section", "similarity", "content")} for c in r["chunks"]])
    rec["mnc_ok"] = mnc_ok(r["answer"], it.get("must_not_contain"))
    crash = it["type"] == "crash"
    if not crash:
        rank = evidence_rank(it["evidence"], r["chunks"])
        rec.update(evidence_rank=rank, hit=rank is not None)
    if r["refused"]:
        if crash:
            rec.update(honest=True, faithful=True, reason="refused")
        else:
            rec.update(correct=False, faithful=True, reason="false refusal")
    else:
        try:
            d, jm, raw = judge("crash" if crash else "normal", it["question"], it["ground_truth"], r["chunks"], r["answer"])
            rec["judge_model"] = jm
            key = "honest" if crash else "correct"
            if d is None or not isinstance(d.get(key), bool) or not isinstance(d.get("faithful"), bool):
                rec["judge_error"] = "unparseable: " + (raw or "")[:150]
            else:
                rec.update({key: d[key], "faithful": d["faithful"], "reason": str(d.get("reason", ""))})
        except Exception as e:
            rec["judge_error"] = f"{type(e).__name__}: {str(e)[:200]}"
    if not crash:
        rec["quadrant"] = None if rec["judge_error"] else quadrant(rec["hit"], rec["correct"])
    rec["latency_ms"] = round((time.perf_counter() - t0) * 1000)
    return rec


def yn(v):
    return "-" if v is None else ("Y" if v else "N")


def print_items(recs):
    print(f"{'id':<6}{'type':<7}{'hit(rank)':<10}{'refused':<18}{'corr/hon':<9}{'faith':<6}{'mnc':<5}{'model':<26}{'max_sim'}")
    for r in recs:
        if r.get("error"):
            print(f"{r['id']:<6}{r['type']:<7}ERROR {r['error'][:80]}")
            continue
        hit = "-" if r["type"] == "crash" else (f"Y({r['evidence_rank']})" if r["hit"] else "N")
        ref = f"Y({r['refusal_reason']})" if r["refused"] else "N"
        ch = "judge_err" if r.get("judge_error") else yn(r.get("honest") if r["type"] == "crash" else r.get("correct"))
        print(f"{r['id']:<6}{r['type']:<7}{hit:<10}{ref:<18}{ch:<9}{yn(r.get('faithful')):<6}{yn(r['mnc_ok']):<5}{str(r.get('model') or '-'):<26}{r['max_sim']:.3f}")


def print_summary(s):
    print("\n== SUMMARY ==")
    for label, k in (("Hit Rate", "hit_rate"), ("Accuracy", "accuracy"), ("Faithfulness", "faithfulness"),
                     ("Crash honesty", "crash_honesty"), ("False refusals", "false_refusals"),
                     ("MNC violations", "mnc_violations"), ("Errors", "errors"), ("Judge errors", "judge_errors")):
        print(f"{label:<16}{fmt(s[k])}")
    print("Quadrants       " + ", ".join(f"{k}={v}" for k, v in s["quadrant"].items()))
    print(f"Threshold: min max_sim normal/trap={s['min_sim_normal']}, max max_sim crash={s['max_sim_crash']}, "
          f"highest threshold keeping all normal/trap above it={s['best_threshold']}")
    print(f"Avg latency/item: {s['avg_latency_ms']} ms")


def run(a):
    from app import config, llm
    a.mode = a.mode or config.SEARCH_MODE
    threshold = config.SIM_THRESHOLD if a.threshold is None else a.threshold
    items = json.load(open(GOLDEN, encoding="utf-8"))
    if a.ids:
        want = {x.strip() for x in a.ids.split(",")}
        items = [i for i in items if i["id"] in want]
    if a.limit:
        items = items[:a.limit]
    recs = []
    for it in items:
        rec = eval_item(it, a.mode, a.top_k, threshold)
        recs.append(rec)
        print(f"  {rec['id']} done" + (f" ERROR {rec['error']}" if rec.get("error") else ""), file=sys.stderr, flush=True)
    s = summarize(recs)
    cfg = {"tag": a.tag, "mode": a.mode, "top_k": a.top_k, "threshold": threshold,
           "chunk_tokens": config.CHUNK_TOKENS, "chunk_overlap": config.CHUNK_OVERLAP,
           "timestamp": datetime.now().isoformat(timespec="seconds"),
           "chat_models": config.CHAT_MODELS, "judge_first": JUDGE_FIRST,
           "answer_models_used": sorted({r["model"] for r in recs if r.get("model")}),
           "judge_models_used": sorted({r["judge_model"] for r in recs if r.get("judge_model")})}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{a.tag}.json").write_text(json.dumps({"config": cfg, "summary": s, "records": recs}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"tag={a.tag} mode={a.mode} top_k={a.top_k} threshold={threshold} items={len(recs)}")
    print_items(recs)
    print_summary(s)


def compare(tags):
    data = {}
    for t in tags:
        data[t] = summarize(json.load(open(RESULTS / f"{t}.json", encoding="utf-8"))["records"])
    rows = [("Hit Rate", "hit_rate"), ("Accuracy", "accuracy"), ("Faithfulness", "faithfulness"),
            ("Crash honesty", "crash_honesty"), ("False refusals", "false_refusals"),
            ("MNC violations", "mnc_violations"), ("Errors", "errors"), ("Judge errors", "judge_errors")]
    w = max(14, *(len(t) + 2 for t in tags))
    print(f"{'metric':<20}" + "".join(f"{t:<{w}}" for t in tags))
    for label, k in rows:
        print(f"{label:<20}" + "".join(f"{fmt(data[t][k]):<{w}}" for t in tags))
    for q in ("GOOD", "FIX_GENERATION", "FIX_RETRIEVAL", "LUCKY"):
        print(f"{'Q:' + q:<20}" + "".join(f"{data[t]['quadrant'][q]:<{w}}" for t in tags))
    for label, k in (("min sim normal", "min_sim_normal"), ("max sim crash", "max_sim_crash"),
                     ("best threshold", "best_threshold"), ("avg latency ms", "avg_latency_ms")):
        print(f"{label:<20}" + "".join(f"{str(round(data[t][k], 3) if isinstance(data[t][k], float) else data[t][k]):<{w}}" for t in tags))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag")
    ap.add_argument("--mode", choices=["hybrid", "vector"], default=None, help="default: SEARCH_MODE from .env")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--ids")
    ap.add_argument("--compare", nargs="+")
    a = ap.parse_args()
    if a.compare:
        return compare(a.compare)
    if not a.tag:
        ap.error("--tag or --compare required")
    run(a)


if __name__ == "__main__":
    main()
