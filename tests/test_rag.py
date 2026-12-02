import pytest
from fastapi.testclient import TestClient

from app import main, rag

CH = [
    dict(id=11, doc_id="d1", doc_title="Доставка", section="Зоны", version="1.0", content="aaa",
         similarity=0.8, vector_rank=1, fts_rank=2, score=0.03),
    dict(id=12, doc_id="d2", doc_title="Возврат", section="Сроки", version="2.0", content="bbb",
         similarity=0.6, vector_rank=2, fts_rank=None, score=0.02),
]


@pytest.fixture
def env(monkeypatch):
    calls = {"chat": 0}
    monkeypatch.setattr(rag.llm, "embed", lambda t: [[0.0]])
    monkeypatch.setattr(rag, "_search", lambda m, q, e, k: [dict(c) for c in CH])

    def setchat(out):
        def fake(msgs, **kw):
            calls["chat"] += 1
            return out
        monkeypatch.setattr(rag.llm, "chat", fake)
    return calls, setchat


def test_low_similarity(env):
    calls, setchat = env
    setchat("x")
    r = rag.answer("q", threshold=0.9)
    assert r["refused"] and r["refusal_reason"] == "low_similarity"
    assert calls["chat"] == 0 and r["prompt"] is None and r["answer"] == rag.REFUSAL


def test_sources_mapped(env):
    _, setchat = env
    setchat("Ответ тут.\nИСТОЧНИКИ: 2")
    r = rag.answer("q", threshold=0.3)
    assert not r["refused"]
    assert r["sources"] == [{"doc_title": "Возврат", "section": "Сроки", "version": "2.0", "chunk_ids": [12]}]
    assert "ИСТОЧНИКИ" not in r["answer"]
    assert r["answer"].endswith("📌 Источник: Возврат, раздел «Сроки» (v2.0)")
    assert [c["cited"] for c in r["chunks"]] == [False, True]


def test_none(env):
    _, setchat = env
    setchat(rag.REFUSAL + "\nИСТОЧНИКИ: нет")
    r = rag.answer("q", threshold=0.3)
    assert r["refused"] and r["refusal_reason"] == "llm_no_answer" and r["sources"] == []


def test_missing_line_and_out_of_range(env):
    _, setchat = env
    setchat("Просто ответ")
    r = rag.answer("q", threshold=0.3)
    assert r["citation_missing"] and r["sources"] == [] and not r["refused"]
    setchat("Ответ\nИСТОЧНИКИ: 1, 7")
    r = rag.answer("q", threshold=0.3)
    assert len(r["sources"]) == 1 and r["sources"][0]["chunk_ids"] == [11]


def test_validation_and_examples():
    c = TestClient(main.app)
    assert c.post("/api/chat", json={"question": ""}).status_code == 422
    assert c.post("/api/chat", json={"question": "x", "top_k": 99}).status_code == 422
    assert len(c.get("/api/examples").json()) > 0


class FakeConn:
    def __init__(self, fused, exact):
        self.fused, self.exact, self.sql = fused, exact, []

    def execute(self, sql, params=()):
        self.sql.append((sql, params))
        rows = self.exact if "strpos" in sql else self.fused
        return type("Cur", (), {"fetchall": lambda _: rows})()


def _row(i, content="x"):
    return (i, "d", "T", "S", "1", content, 0.5, 1, None, 0.02)


def _exact_row(i):
    return (i, "d", "T", "S", "1", "ERR_CERT_DATE_INVALID", 0.4, None, None, 1.0)


def test_exact_pinned_first(monkeypatch):
    conn = FakeConn([_row(1), _row(2), _row(3)], [_exact_row(99)])
    monkeypatch.setattr(rag, "_db", lambda: conn)
    rows = rag._search("hybrid", "что значит ERR_CERT_DATE_INVALID?", [0.0], 3)
    assert [r["id"] for r in rows] == [99, 1, 2]
    assert rows[0]["pinned"] is True and "pinned" not in rows[1]
    sql, params = conn.sql[1]
    assert "ERR_CERT_DATE_INVALID" in params and "ERR_CERT_DATE_INVALID" not in sql


def test_no_identifier_no_exact_lookup(monkeypatch):
    conn = FakeConn([_row(1)], [_exact_row(99)])
    monkeypatch.setattr(rag, "_db", lambda: conn)
    rows = rag._search("vector", "сколько дней отпуск, vacation PDF", [0.0], 3)
    assert [r["id"] for r in rows] == [1] and len(conn.sql) == 1


def test_exact_dedupe(monkeypatch):
    conn = FakeConn([_row(1), _row(99), _row(2)], [_exact_row(99)])
    monkeypatch.setattr(rag, "_db", lambda: conn)
    rows = rag._search("hybrid", "ERR_CERT_DATE_INVALID", [0.0], 5)
    assert [r["id"] for r in rows] == [99, 1, 2]


@pytest.mark.parametrize("q,want", [
    ("ERR_CERT_DATE_INVALID", ["ERR_CERT_DATE_INVALID"]),
    ("ошибка HTTP-404 тут", ["HTTP-404"]),
    ("артикул SKU12345.", ["SKU12345"]),
    ("счёт INV-2024-001 и WI-FI", ["INV-2024-001", "WI-FI"]),
    ("отпуск vacation PDF Wi-Fi 404 abc", []),
])
def test_identifiers(q, want):
    assert rag._identifiers(q) == want
