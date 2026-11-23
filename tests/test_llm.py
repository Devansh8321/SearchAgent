"""Pacing + 429 backoff + provider turn logs for chat_completions_create."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from search_agent import llm


class RateLimitError(Exception):
    def __init__(self, message: str = "rate limited", *, retry_after: str | None = None):
        super().__init__(message)
        self.status_code = 429
        headers = {}
        if retry_after is not None:
            headers["retry-after"] = retry_after
        self.response = SimpleNamespace(status_code=429, headers=headers)


class FakeCompletions:
    def __init__(self, outcomes: list[object]):
        self.outcomes = list(outcomes)
        self.calls = 0
        self.last_kwargs: dict | None = None

    def create(self, **kwargs):
        self.calls += 1
        self.last_kwargs = dict(kwargs)
        item = self.outcomes.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class FakeClient:
    def __init__(self, outcomes: list[object]):
        self.chat = SimpleNamespace(completions=FakeCompletions(outcomes))


def _completion(
    *,
    content: str = "hi",
    model: str = "m",
    prompt_tokens: int = 3,
    completion_tokens: int = 1,
):
    return SimpleNamespace(
        id="chatcmpl-x",
        model=model,
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens
        ),
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(role="assistant", content=content, tool_calls=None)
            )
        ],
        model_dump=lambda exclude_none=True: {
            "id": "chatcmpl-x",
            "model": model,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            },
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": content,
                    }
                }
            ],
        },
    )


@pytest.fixture(autouse=True)
def _reset_pace(monkeypatch):
    monkeypatch.setenv("LLM_MIN_INTERVAL_SEC", "0")
    monkeypatch.setenv("LLM_MAX_RETRIES", "3")
    monkeypatch.setenv("LLM_RETRY_BASE_SEC", "0.01")
    monkeypatch.setenv("LLM_RETRY_MAX_SEC", "0.05")
    with llm._pace_lock:
        llm._last_request = 0.0
    yield


def test_succeeds_without_retry():
    client = FakeClient([{"ok": True}])
    out = llm.chat_completions_create(client, model="m", messages=[])
    assert out == {"ok": True}
    assert client.chat.completions.calls == 1


def test_retries_rate_limit_then_succeeds(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(llm.time, "sleep", lambda s: sleeps.append(s))
    client = FakeClient([RateLimitError(), RateLimitError(), {"ok": True}])
    out = llm.chat_completions_create(client, model="m", messages=[])
    assert out == {"ok": True}
    assert client.chat.completions.calls == 3
    assert len(sleeps) >= 2  # backoff sleeps (pacing is 0)


def test_exhausts_retries_and_raises(monkeypatch):
    monkeypatch.setenv("LLM_MAX_RETRIES", "1")
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    client = FakeClient([RateLimitError(), RateLimitError()])
    with pytest.raises(RateLimitError):
        llm.chat_completions_create(client, model="m", messages=[])
    assert client.chat.completions.calls == 2


def test_non_rate_limit_not_retried(monkeypatch):
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    client = FakeClient([ValueError("boom")])
    with pytest.raises(ValueError, match="boom"):
        llm.chat_completions_create(client, model="m", messages=[])
    assert client.chat.completions.calls == 1


def test_respects_retry_after_header(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(llm.time, "sleep", lambda s: sleeps.append(s))
    client = FakeClient([RateLimitError(retry_after="0.02"), {"ok": True}])
    llm.chat_completions_create(client, model="m", messages=[])
    assert sleeps and sleeps[0] == pytest.approx(0.02)


def test_pacing_waits_between_calls(monkeypatch):
    monkeypatch.setenv("LLM_MIN_INTERVAL_SEC", "0.05")
    sleeps: list[float] = []
    real_monotonic = time.monotonic
    # Advance fake clock only via sleep so pacing sees elapsed time.
    clock = {"t": real_monotonic()}

    def fake_monotonic():
        return clock["t"]

    def fake_sleep(s):
        sleeps.append(s)
        clock["t"] += s

    monkeypatch.setattr(llm.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(llm.time, "sleep", fake_sleep)
    with llm._pace_lock:
        llm._last_request = 0.0

    client = FakeClient([{"a": 1}, {"b": 2}])
    llm.chat_completions_create(client, model="m", messages=[])
    llm.chat_completions_create(client, model="m", messages=[])
    assert any(s >= 0.049 for s in sleeps)


def test_provider_log_naming_and_content(tmp_path: Path):
    tools = [{"type": "function", "function": {"name": "search", "parameters": {}}}]
    messages = [{"role": "user", "content": "go"}]
    client = FakeClient([_completion(content="done")])
    out = llm.chat_completions_create(
        client,
        model="m",
        messages=messages,
        tools=tools,
        timeout=900,
        provider_log_dir=tmp_path,
        provider_log_prefix="research01",
        provider_log_turn=1,
        provider_log_kind="agent_turn",
    )
    assert out.id == "chatcmpl-x"
    # Log kwargs must not reach the OpenAI client.
    assert client.chat.completions.last_kwargs is not None
    assert "provider_log_dir" not in client.chat.completions.last_kwargs
    path = tmp_path / "research01_0001.json"
    assert path.is_file()
    payload = json.loads(path.read_text())
    assert payload["kind"] == "agent_turn"
    assert payload["prefix"] == "research01"
    assert payload["turn"] == 1
    assert payload["request"]["model"] == "m"
    assert payload["request"]["messages"] == messages
    assert payload["request"]["tools"] == tools
    assert payload["request"]["timeout"] == 900
    assert payload["response"]["id"] == "chatcmpl-x"
    assert payload["response"]["message"]["content"] == "done"
    assert payload["retries"] == []


def test_provider_log_records_retries_then_success(tmp_path: Path, monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(llm.time, "sleep", lambda s: sleeps.append(s))
    client = FakeClient([RateLimitError(), _completion(content="ok")])
    llm.chat_completions_create(
        client,
        model="m",
        messages=[],
        provider_log_dir=tmp_path,
        provider_log_prefix="supervisor",
        provider_log_turn=2,
    )
    path = tmp_path / "supervisor_0002.json"
    payload = json.loads(path.read_text())
    assert len(payload["retries"]) == 1
    assert payload["retries"][0]["attempt"] == 1
    assert "RateLimitError" in payload["retries"][0]["error"]
    assert "slept_sec" in payload["retries"][0]
    assert payload["response"]["message"]["content"] == "ok"
    # Only one numbered file for the logical turn.
    assert list(tmp_path.glob("supervisor_*.json")) == [path]


def test_provider_log_skipped_without_dir():
    client = FakeClient([_completion()])
    llm.chat_completions_create(client, model="m", messages=[])
    assert client.chat.completions.calls == 1
