import openai
import httpx

from app import config, llm


def _err(cls):
    req = httpx.Request("POST", "http://x")
    return cls("quota", response=httpx.Response(429, request=req), body=None)


class FakeCompletions:
    def __init__(self, failing):
        self.failing, self.calls = failing, []

    def create(self, model, messages, **kw):
        self.calls.append(model)
        if model in self.failing:
            raise _err(openai.RateLimitError)
        msg = type("M", (), {"content": f"from {model}"})
        return type("R", (), {"choices": [type("C", (), {"message": msg})]})


def test_falls_back_and_cools_down(monkeypatch):
    fake = FakeCompletions({"a"})
    monkeypatch.setattr(llm, "_chat_client", type("Cl", (), {"chat": type("Ch", (), {"completions": fake})}))
    monkeypatch.setattr(config, "CHAT_MODELS", ["a", "b"])
    monkeypatch.setattr(llm, "_cooldown", {})
    assert llm.chat([]) == "from b" and llm.last_model == "b"
    assert llm.chat([]) == "from b"
    assert fake.calls == ["a", "b", "b"]  # "a" skipped while cooling down


def test_all_failing_raises(monkeypatch):
    fake = FakeCompletions({"a", "b"})
    monkeypatch.setattr(llm, "_chat_client", type("Cl", (), {"chat": type("Ch", (), {"completions": fake})}))
    monkeypatch.setattr(config, "CHAT_MODELS", ["a", "b"])
    monkeypatch.setattr(llm, "_cooldown", {})
    try:
        llm.chat([])
        assert False, "expected RuntimeError"
    except RuntimeError as e:
        assert "a: RateLimitError" in str(e)
