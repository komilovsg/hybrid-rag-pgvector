import pytest

from app import config
from app.ingest import ntok, load_all

IDS = {"catalog", "delivery", "error_codes", "faq", "forms", "loyalty", "payment", "returns_v1", "returns_v2", "warranty"}


@pytest.fixture(scope="module")
def docs():
    return {d["doc_id"]: d for d in load_all(config.CHUNK_TOKENS, config.CHUNK_OVERLAP)}


def test_all_docs_parsed(docs):
    assert set(docs) == IDS and len(docs) == 10


def test_status(docs):
    assert docs["returns_v1"]["status"] == "archived"
    assert all(d["status"] == "active" for k, d in docs.items() if k != "returns_v1")


def test_catalog_row_is_self_contained(docs):
    lines = [l for _, body in docs["catalog"]["sections"] for l in body.splitlines()]
    assert any("KM-2040" in l and "24 990" in l for l in lines)
    assert not any("KM-2040" in l and "KM-2050" in l for l in lines)


def test_returns_v2_exception_in_last_chunk(docs):
    d = docs["returns_v2"]
    chunks = [c for c in d["chunks"] if c["section"] == "Условия возврата"]
    assert len(chunks) >= 2
    marker = "Исключение: товары категории «Уценка»"
    assert marker in chunks[-1]["text"]


def test_chunk_size_limit(docs):
    for d in docs.values():
        for c in d["chunks"]:
            assert ntok(c["text"]) <= config.CHUNK_TOKENS, (d["doc_id"], c["chunk_index"])


def test_pdf_sections(docs):
    names = [s for s, _ in docs["returns_v2"]["sections"]]
    assert len(names) >= 4
    assert all(len(n) < 60 and not n.endswith((".", ";", ":")) for n in names)
    for pdf in ("returns_v1", "warranty"):
        assert all(len(s) < 60 for s, _ in docs[pdf]["sections"])
