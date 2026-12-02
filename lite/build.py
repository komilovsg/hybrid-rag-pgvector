#!/usr/bin/env python3
"""Build lite/rag-lite.html: inject docs_src/*.md and eval/golden_set.json into template.html."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LITE = Path(__file__).resolve().parent


def js_json(obj) -> str:
    # "</" would close the <script> tag; "<\/" is a valid JSON escape for "/"
    return json.dumps(obj, ensure_ascii=False).replace("</", "<\\/")


def main() -> None:
    docs = [{"file": p.name, "text": p.read_text(encoding="utf-8")} for p in sorted((ROOT / "docs_src").glob("*.md"))]
    golden = json.loads((ROOT / "eval" / "golden_set.json").read_text(encoding="utf-8"))
    assert len(docs) == 10, f"expected 10 docs, got {len(docs)}"
    assert len(golden) == 25, f"expected 25 golden items, got {len(golden)}"

    tpl = (LITE / "template.html").read_text(encoding="utf-8")
    for ph in ("__DOCS_JSON__", "__GOLDEN_JSON__"):
        assert tpl.count(ph) == 1, f"placeholder {ph} must appear exactly once"
    out = tpl.replace("__DOCS_JSON__", js_json(docs)).replace("__GOLDEN_JSON__", js_json(golden))

    assert not re.search(r"AIza[0-9A-Za-z_\-]{20,}", out), "key-like string (AIza...) found"
    assert not re.search(r"\bAQ\.[0-9A-Za-z_\-]{20,}", out), "key-like string (AQ....) found"
    (LITE / "rag-lite.html").write_text(out, encoding="utf-8")
    size = (LITE / "rag-lite.html").stat().st_size
    print(f"OK: {len(docs)} docs, {len(golden)} golden items, rag-lite.html = {size} bytes ({size / 1024:.0f} KB)")
    if size > 400 * 1024:
        sys.exit("WARNING: file is larger than 400 KB")


if __name__ == "__main__":
    main()
