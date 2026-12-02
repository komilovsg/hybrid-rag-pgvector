import json
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app import config, rag

ROOT = Path(__file__).resolve().parent.parent
app = FastAPI(title="RAG assistant")


class ChatIn(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    mode: Literal["hybrid", "vector"] = config.SEARCH_MODE
    top_k: int = Field(default=config.TOP_K, ge=1, le=10)
    threshold: float = Field(default=config.SIM_THRESHOLD, ge=0, le=1)


def _mask(e: Exception) -> str:
    msg = f"{type(e).__name__}: {e}"
    for s in (config.DATABASE_URL, config.LLM_API_KEY):
        if s:
            msg = msg.replace(s, "***")
    return msg[:200]


@app.get("/")
def index():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.post("/api/chat")
def chat(body: ChatIn):
    try:
        return rag.answer(body.question.strip(), body.mode, body.top_k, body.threshold)
    except Exception as e:
        raise HTTPException(status_code=502, detail=_mask(e))


@app.get("/api/examples")
def examples():
    data = json.loads((ROOT / "eval" / "golden_set.json").read_text(encoding="utf-8"))
    return [{"id": x["id"], "question": x["question"], "type": x["type"]} for x in data]
