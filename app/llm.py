import time

import openai
from openai import OpenAI

from app import config

client = OpenAI(api_key=config.LLM_API_KEY, base_url=config.LLM_BASE_URL, max_retries=2)
# Chat calls fail over to the next model instead of retrying, so a quota hit costs ~1 s, not a minute.
_chat_client = client.with_options(max_retries=0, timeout=30)

COOLDOWN_S = 60
_cooldown: dict[str, float] = {}  # model -> time until which it is skipped
last_model: str | None = None  # ponytail: module global, fine for a single-process demo


def embed(texts: list[str]) -> list[list[float]]:
    out: list[list[float]] = []
    for i in range(0, len(texts), 100):
        r = client.embeddings.create(model=config.EMBED_MODEL, input=texts[i:i + 100], dimensions=config.EMBED_DIM)
        out += [d.embedding for d in r.data]
    return out


def chat(messages: list[dict], **kw) -> str:
    """Try CHAT_MODELS in order; skip models cooling down after a quota/overload error."""
    global last_model
    now = time.time()
    ready = [m for m in config.CHAT_MODELS if _cooldown.get(m, 0) <= now]
    errors = []
    for model in ready or config.CHAT_MODELS:  # all cooling down -> try everything anyway
        try:
            r = _chat_client.chat.completions.create(model=model, messages=messages, **kw)
        except (openai.RateLimitError, openai.InternalServerError, openai.APITimeoutError,
                openai.APIConnectionError, openai.NotFoundError) as e:
            _cooldown[model] = time.time() + COOLDOWN_S
            errors.append(f"{model}: {type(e).__name__}")
            continue
        last_model = model
        return r.choices[0].message.content or ""
    raise RuntimeError("Все модели недоступны (лимиты Gemini): " + "; ".join(errors))
