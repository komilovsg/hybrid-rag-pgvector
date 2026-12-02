"""Ingest docs/ into the chunks table: parse -> split by section -> chunk -> embed -> write."""
import argparse
import re
import sys
from pathlib import Path

import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app import config

DOCS = Path(__file__).resolve().parent.parent / "docs"
HEADER_RE = re.compile(r"^(Документ|ID|Версия|Действует с|Статус):\s*(.*)$")
PDF_HEADINGS = {18: "h1", 14: "h2", 12: "h3"}  # font sizes used by scripts/build_docs.py
ENC = tiktoken.get_encoding("cl100k_base")


def ntok(s: str) -> int:
    return len(ENC.encode(s))


# ---- readers: each returns a list of (kind, text); kind in h1/h2/h3/p/li/row ----
def read_md(path):
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if m := re.match(r"(#{1,3}) (.*)", s):
            items.append((f"h{len(m.group(1))}", m.group(2)))
        elif s.startswith("- "):
            items.append(("li", s))
        elif s:
            items.append(("p", s))
    return items


def read_docx(path):
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    d, items = Document(str(path)), []
    for el in d.element.body.iterchildren():
        if el.tag.endswith("}p"):
            p = Paragraph(el, d)
            style, text = p.style.name, p.text.strip()
            if not text:
                continue
            if m := re.fullmatch(r"Heading (\d)", style):
                items.append((f"h{m.group(1)}", text))
            else:
                items.append(("li" if "List" in style else "p", text))
        elif el.tag.endswith("}tbl"):
            rows = [[c.text.strip() for c in r.cells] for r in Table(el, d).rows]
            for r in rows[1:]:  # one self-contained line per row, using the header row
                items.append(("row", "; ".join(f"{h}: {v}" for h, v in zip(rows[0], r))))
    return items


def read_pdf(path):
    from pypdf import PdfReader

    items = []
    for page in PdfReader(str(path)).pages:
        frags = []  # (y, size, text) per text-show op, in drawing order

        def visit(text, cm, tm, font, size):
            if text.strip():
                frags.append((round(tm[5] * cm[3] + cm[5], 1), round(size * (tm[3] or 1) * cm[3]), text))

        page.extract_text(visitor_text=visit)
        prev_y = None
        for y, size, text in frags:
            text = " ".join(text.split())
            kind = PDF_HEADINGS.get(size, "p")
            # same paragraph: body text that continues one line below the previous fragment
            cont = prev_y is not None and kind == "p" and items and items[-1][0] == "p" and 0 < prev_y - y < 17.5
            if cont:
                items[-1] = ("p", items[-1][1] + " " + text)
            else:
                items.append(("li" if text.startswith("•") and kind == "p" else kind, text))
            prev_y = y
    return items


READERS = {".md": read_md, ".docx": read_docx, ".pdf": read_pdf}


def parse_doc(path: Path) -> dict:
    items = READERS[path.suffix](path)
    meta = {}
    while items and items[0][0] == "p" and (m := HEADER_RE.match(items[0][1])):
        meta[m.group(1)] = m.group(2).strip()
        items.pop(0)
    for key in ("ID", "Документ", "Статус"):
        if not meta.get(key):
            raise ValueError(f"{path.name}: header field '{key}' missing")
    if meta["Статус"] not in ("active", "archived"):
        raise ValueError(f"{path.name}: bad status {meta['Статус']!r}")
    sections, name, buf = [], "Общее", []

    def flush():
        parts = []
        for kind, text in buf:  # bullets/table rows stay on adjacent lines, paragraphs get a blank line
            glue = "\n" if parts and kind in ("li", "row") and prev[0] in ("li", "row") else "\n\n"
            parts.append((glue if parts else "") + text)
            prev[0] = kind
        body = "".join(parts).strip()
        if body:
            sections.append((name, body))

    prev = [None]
    for kind, text in items:
        if kind == "h2":
            flush()
            name, buf = text, []
        elif kind != "h1" or buf:
            buf.append((kind, text))
    flush()
    return {"doc_id": meta["ID"], "doc_title": meta["Документ"], "version": meta.get("Версия"),
            "status": meta["Статус"], "source_file": path.name, "sections": sections}


def chunk_doc(doc: dict, chunk: int, overlap: int) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base", chunk_size=chunk, chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""])
    out = []
    for section, body in doc["sections"]:
        head = f"[Документ: {doc['doc_title']} | Раздел: {section} | Версия: {doc['version']}]"
        for piece in splitter.split_text(body):
            out.append({"section": section, "text": piece, "content": f"{head}\n{piece}"})
    for i, c in enumerate(out):
        c["chunk_index"], c["tokens"] = i, ntok(c["content"])
    return out


def load_all(chunk: int, overlap: int) -> list[dict]:
    docs = []
    for p in sorted(DOCS.iterdir()):
        if p.suffix in READERS:
            d = parse_doc(p)
            d["chunks"] = chunk_doc(d, chunk, overlap)
            docs.append(d)
    return docs


def write_doc(conn, d: dict, embeddings: list[list[float]]):
    with conn.transaction():
        conn.execute("delete from chunks where doc_id=%s", (d["doc_id"],))
        for c, emb in zip(d["chunks"], embeddings):
            conn.execute(
                "insert into chunks (doc_id, doc_title, section, version, status, source_file, chunk_index, content, embedding)"
                " values (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                (d["doc_id"], d["doc_title"], c["section"], d["version"], d["status"], d["source_file"],
                 c["chunk_index"], c["content"], emb))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk", type=int, default=config.CHUNK_TOKENS)
    ap.add_argument("--overlap", type=int, default=config.CHUNK_OVERLAP)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--show", metavar="DOC_ID")
    a = ap.parse_args()
    docs = load_all(a.chunk, a.overlap)

    if a.show:
        for d in docs:
            if d["doc_id"] == a.show:
                for c in d["chunks"]:
                    print(f"----- chunk {c['chunk_index']} ({c['tokens']} tokens) -----\n{c['content']}")
        return

    if not a.dry_run:
        import psycopg
        from pgvector.psycopg import register_vector

        from app import llm

        try:
            conn = psycopg.connect(config.DATABASE_URL, autocommit=True)
            register_vector(conn)
            for d in docs:
                embs = llm.embed([c["content"] for c in d["chunks"]])
                write_doc(conn, d, embs)
        except Exception as e:  # never leak the DSN / key through the message
            msg = str(e)
            for secret in (config.DATABASE_URL, config.LLM_API_KEY):
                if secret:
                    msg = msg.replace(secret, "***")
            sys.exit(f"ingest failed: {type(e).__name__}: {msg[:300]}")

    print(f"{'doc_id':<14}{'status':<10}{'sections':>9}{'chunks':>8}{'avg tok':>9}{'max tok':>9}")
    tot = [0, 0, 0, 0]
    for d in docs:
        t = [c["tokens"] for c in d["chunks"]]
        print(f"{d['doc_id']:<14}{d['status']:<10}{len(d['sections']):>9}{len(t):>8}{sum(t) // max(len(t), 1):>9}{max(t, default=0):>9}")
        tot = [tot[0] + len(d["sections"]), tot[1] + len(t), tot[2] + sum(t), max(tot[3], max(t, default=0))]
    print(f"{'TOTAL':<24}{tot[0]:>9}{tot[1]:>8}{tot[2] // max(tot[1], 1):>9}{tot[3]:>9}")


if __name__ == "__main__":
    main()
