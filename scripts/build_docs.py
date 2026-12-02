"""Build docs/ from docs_src/*.md. Supports: #/##/### headings, paragraphs (one per line), '- ' bullets, tables."""
import os
import re
import shutil
from pathlib import Path

from docx import Document
from fpdf import FPDF

ROOT = Path(__file__).resolve().parent.parent
SRC, OUT = ROOT / "docs_src", ROOT / "docs"
FONT = os.environ.get("PDF_FONT", "/System/Library/Fonts/Supplemental/Arial Unicode.ttf")
FORMATS = {
    "returns_v1": "pdf", "returns_v2": "pdf", "catalog": "docx", "error_codes": "md",
    "delivery": "md", "loyalty": "docx", "warranty": "pdf", "payment": "md",
    "forms": "docx", "faq": "md",
}


def parse(text):
    """Yield (kind, value): h1/h2/h3, p, li, table(list of rows)."""
    lines, i = text.splitlines(), 0
    while i < len(lines):
        s = lines[i].strip()
        if not s:
            i += 1
        elif s.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            yield "table", rows
        else:
            m = re.match(r"(#{1,3}) (.*)", s)
            if m:
                yield f"h{len(m.group(1))}", m.group(2)
            elif s.startswith("- "):
                yield "li", s[2:]
            else:
                yield "p", s
            i += 1


def build_docx(text, path):
    d = Document()
    for kind, v in parse(text):
        if kind[0] == "h":
            d.add_heading(v, level=int(kind[1]))
        elif kind == "li":
            d.add_paragraph(v, style="List Bullet")
        elif kind == "p":
            d.add_paragraph(v)
        else:
            t = d.add_table(rows=len(v), cols=len(v[0]), style="Table Grid")
            for r, row in enumerate(v):
                for c, cell in enumerate(row):
                    t.cell(r, c).text = cell
    d.save(path)


def build_pdf(text, path):
    pdf = FPDF()
    pdf.add_font("F", "", FONT)
    pdf.add_page()
    sizes = {"h1": 18, "h2": 14, "h3": 12}
    for kind, v in parse(text):
        if kind in sizes:
            pdf.ln(3)
            pdf.set_font("F", "", sizes[kind])
            pdf.multi_cell(0, 8, v, new_x="LMARGIN", new_y="NEXT", markdown=False)
            pdf.set_draw_color(0)
            pdf.line(pdf.l_margin, pdf.get_y(), pdf.l_margin + 40, pdf.get_y())
            pdf.ln(2)
        elif kind in ("p", "li"):
            pdf.set_font("F", "", 10)
            pdf.multi_cell(0, 5.5, ("•  " if kind == "li" else "") + v, new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1.5)
        else:
            pdf.set_font("F", "", 9)
            with pdf.table() as t:
                for row in v:
                    r = t.row()
                    for cell in row:
                        r.cell(cell)
            pdf.ln(2)
    pdf.output(str(path))


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir()
    for doc_id, fmt in FORMATS.items():
        text = (SRC / f"{doc_id}.md").read_text(encoding="utf-8")
        dst = OUT / f"{doc_id}.{fmt}"
        {"md": lambda t, p: p.write_text(t, encoding="utf-8"), "pdf": build_pdf, "docx": build_docx}[fmt](text, dst)
        print("built", dst.name)


if __name__ == "__main__":
    main()
