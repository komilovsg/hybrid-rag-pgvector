import os

from dotenv import load_dotenv

load_dotenv()

DATABASE_URL: str = os.getenv("DATABASE_URL", "")
LLM_API_KEY: str = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL: str | None = os.getenv("LLM_BASE_URL") or None
CHAT_MODELS: list[str] = [m.strip() for m in os.getenv("CHAT_MODELS", os.getenv("CHAT_MODEL", "")).split(",") if m.strip()]
EMBED_MODEL: str = os.getenv("EMBED_MODEL", "gemini-embedding-001")
EMBED_DIM: int = int(os.getenv("EMBED_DIM", "1536"))
SIM_THRESHOLD: float = float(os.getenv("SIM_THRESHOLD", "0.35"))
SEARCH_MODE: str = os.getenv("SEARCH_MODE", "vector")
TOP_K: int = int(os.getenv("TOP_K", "5"))
CHUNK_TOKENS: int = int(os.getenv("CHUNK_TOKENS", "400"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "60"))
