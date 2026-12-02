# Hybrid RAG on Postgres + pgvector

A small, honest RAG chatbot that answers questions from a set of company documents
(Markdown, PDF, DOCX) and cites its sources. Everything lives in one Postgres database:
vectors in pgvector, keywords in the built-in full-text search, fused with Reciprocal Rank
Fusion in a single SQL function.

## How retrieval works

```
question ──► exact-match pin ──► (codes like ERR_CERT_DATE_INVALID found word for word)
         └─► semantic search (pgvector) ─┐
         └─► keyword search (Postgres FTS)┴─► RRF: Σ weight / (k + rank) ──► top-k ──► LLM
```

- **Semantic** finds by meaning: "get my money back" → refund policy.
- **Keyword** finds exact words the embedding may blur.
- **RRF** (`sql/schema.sql`, `hybrid_search`) rewards documents both lists agree on and
  ignores the different score scales.
- **Exact-match pin** (`app/rag.py`): if the question contains an identifier — an error code,
  an ID, a SKU (`ERR_CERT_DATE_INVALID`, `HTTP-404`, `INV-2024-001`) — chunks that contain that
  exact string are put first, and the fused ranking fills the rest. A document that ranks well
  in both lists can no longer push out the one with the code the user pasted.
- If no chunk is similar enough (`SIM_THRESHOLD`), the bot refuses instead of guessing.

## Project layout

| Path | What |
|---|---|
| `sql/schema.sql` | `chunks` table, HNSW + GIN indexes, `hybrid_search` and `vector_only_search` |
| `app/ingest.py` | parse `docs/` → split by section → chunk → embed → write |
| `app/rag.py` | retrieval, exact-match pin, answer with sources |
| `app/main.py` | FastAPI: `POST /api/chat`, `GET /api/examples`, a small web UI at `/` |
| `docs/`, `docs_src/` | sample knowledge base of a made-up electronics shop |
| `eval/` | golden set (25 questions) and the scoring script |
| `lite/` | a single-file HTML version that runs in the browser |

## Run it

1. Postgres with pgvector (Supabase works). Apply the schema:
   ```bash
   psql "$DATABASE_URL" -f sql/schema.sql
   ```
2. Configure:
   ```bash
   cp .env.example .env   # DATABASE_URL, LLM_API_KEY, models, SEARCH_MODE=vector|hybrid
   uv sync
   ```
3. Load the documents and start the app:
   ```bash
   uv run python -m app.ingest
   uv run uvicorn app.main:app --reload
   ```
   Open http://localhost:8000.

Any OpenAI-compatible API works for chat and embeddings (`LLM_BASE_URL`, `CHAT_MODELS`,
`EMBED_MODEL`, `EMBED_DIM`). Chat models fall back in order on rate limits.

## Evaluate

```bash
uv run python eval/run_eval.py --tag baseline --mode hybrid
uv run python eval/run_eval.py --compare baseline vector
```

## Tests

```bash
uv run --with pytest --with httpx pytest -q
```

## License

MIT
