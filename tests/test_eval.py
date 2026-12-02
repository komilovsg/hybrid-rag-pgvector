import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("run_eval", Path(__file__).resolve().parent.parent / "eval" / "run_eval.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def test_norm_whitespace_case_yo():
    assert ev.norm("  Ёлка\n  Зелёная\tТАМ ") == "елка зеленая там"


def test_evidence_rank():
    chunks = [{"content": "что-то другое"}, {"content": "Заказ  хранится\nв пункте 5 ДНЕЙ, зелёный"}]
    assert ev.evidence_rank("хранится в пункте 5 дней", chunks) == 2
    assert ev.evidence_rank("зеленый", chunks) == 2
    assert ev.evidence_rank("нет такого", chunks) is None
    assert ev.evidence_rank(None, chunks) is None


def test_mnc():
    assert ev.mnc_ok("Возврат 30 дней", ["14 дней"])
    assert not ev.mnc_ok("Возврат 14 ДНЕЙ", ["14 дней"])
    assert ev.mnc_ok("x", [])


def test_quadrant():
    assert ev.quadrant(True, True) == "GOOD"
    assert ev.quadrant(True, False) == "FIX_GENERATION"
    assert ev.quadrant(False, False) == "FIX_RETRIEVAL"
    assert ev.quadrant(False, True) == "LUCKY"
    assert ev.quadrant(True, None) is None


def test_parse_judge():
    assert ev.parse_judge('{"correct": true}') == {"correct": True}
    assert ev.parse_judge('Вот:\n```json\n{"correct": false, "faithful": true, "reason": "x"}\n```') == \
        {"correct": False, "faithful": True, "reason": "x"}
    assert ev.parse_judge("no json") is None
    assert ev.parse_judge("{broken") is None


def rec(id, type, **kw):
    base = {"id": id, "type": type, "error": None, "judge_error": None, "refused": False, "mnc_ok": True,
            "max_sim": 0.5, "latency_ms": 1000}
    base.update(kw)
    return base


def test_summarize_denominators_and_judge_error():
    recs = [
        rec("a", "normal", hit=True, correct=True, faithful=True, quadrant="GOOD", max_sim=0.6),
        rec("b", "trap", hit=True, correct=False, faithful=False, quadrant="FIX_GENERATION", max_sim=0.5),
        rec("c", "normal", hit=False, refused=True, correct=False, faithful=True, quadrant="FIX_RETRIEVAL", max_sim=0.3),
        rec("d", "normal", hit=True, judge_error="bad", quadrant=None, max_sim=0.7),
        rec("e", "crash", refused=True, honest=True, faithful=True, max_sim=0.2),
        rec("f", "crash", honest=False, faithful=True, mnc_ok=False, max_sim=0.4),
        rec("g", "crash", error="boom"),
    ]
    recs[-1].pop("max_sim"); recs[-1].pop("latency_ms")
    s = ev.summarize(recs)
    assert (s["hit_rate"]["n"], s["hit_rate"]["d"]) == (3, 4)
    assert (s["accuracy"]["n"], s["accuracy"]["d"]) == (1, 3)  # d excluded (judge_error)
    assert (s["faithfulness"]["n"], s["faithfulness"]["d"]) == (2, 3)  # answered+judged: a,b,f
    assert (s["crash_honesty"]["n"], s["crash_honesty"]["d"]) == (1, 2)  # g errored
    assert (s["false_refusals"]["n"], s["false_refusals"]["d"]) == (1, 4)
    assert (s["mnc_violations"]["n"], s["mnc_violations"]["d"]) == (1, 7)
    assert (s["errors"]["n"], s["judge_errors"]["n"]) == (1, 1)
    assert s["quadrant"] == {"GOOD": 1, "FIX_GENERATION": 1, "FIX_RETRIEVAL": 1, "LUCKY": 0}
    assert s["min_sim_normal"] == 0.3 and s["max_sim_crash"] == 0.4
    assert ev.fmt(s["hit_rate"]).startswith("3/4")
