"""LLM 调用层测试：用 monkeypatch 假请求，不接真实 API。"""

import json

import pytest

from app.llm import client
from app.llm.client import LLMAuthError, LLMRateLimitError


class FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload or {}
        self.text = text or json.dumps(self._payload, ensure_ascii=False)
        self.ok = 200 <= status_code < 300

    def json(self):
        return self._payload


def _ok_payload(content="你好"):
    return {"choices": [{"message": {"role": "assistant", "content": content}}]}


def test_payload_uses_thinking_not_reasoning_effort(monkeypatch):
    captured = {}

    def fake_post(url, **kwargs):
        captured.update(kwargs["json"])
        return FakeResponse(payload=_ok_payload())

    monkeypatch.setattr(client.requests, "post", fake_post)
    client.chat([{"role": "user", "content": "hi"}])

    assert captured["model"] == "deepseek-flash"
    assert captured["thinking"] == {"type": "disabled"}
    assert "reasoning_effort" not in captured  # 旧写法必须不再出现


def test_thinking_enabled_sets_effort(monkeypatch):
    captured = {}

    def fake_post(url, **kwargs):
        captured.update(kwargs["json"])
        return FakeResponse(payload=_ok_payload())

    monkeypatch.setattr(client.requests, "post", fake_post)
    client.chat([{"role": "user", "content": "hi"}], thinking=True, reasoning_effort="high")
    assert captured["thinking"] == {"type": "enabled"}
    assert captured["reasoning_effort"] == "high"
    assert "temperature" not in captured  # 思考模式下 temperature 不生效，不应传


def test_json_mode_and_tools(monkeypatch):
    captured = {}

    def fake_post(url, **kwargs):
        captured.update(kwargs["json"])
        return FakeResponse(payload=_ok_payload("{}"))

    monkeypatch.setattr(client.requests, "post", fake_post)
    client.chat(
        [{"role": "user", "content": "hi"}],
        json_mode=True,
        tools=[{"type": "function", "function": {"name": "x"}}],
    )
    assert captured["response_format"] == {"type": "json_object"}
    assert len(captured["tools"]) == 1


def test_auth_error(monkeypatch):
    monkeypatch.setattr(
        client.requests, "post", lambda *a, **k: FakeResponse(status_code=401, text="bad key")
    )
    with pytest.raises(LLMAuthError):
        client.chat([{"role": "user", "content": "hi"}])


def test_rate_limit_retries_then_raises(monkeypatch):
    calls = []

    def fake_post(*a, **k):
        calls.append(1)
        return FakeResponse(status_code=429, text="too many")

    monkeypatch.setattr(client.requests, "post", fake_post)
    monkeypatch.setattr(client.time, "sleep", lambda s: None)
    with pytest.raises(LLMRateLimitError):
        client.chat([{"role": "user", "content": "hi"}])
    assert len(calls) == 3  # 首次 + 2 次重试


def test_stream_chat_parses_delta(monkeypatch):
    lines = [
        "data: " + json.dumps({"choices": [{"delta": {"content": "你"}}]}),
        "data: " + json.dumps({"choices": [{"delta": {"content": "好"}}]}),
        "data: [DONE]",
    ]

    class FakeStream:
        ok = True
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def iter_lines(self, decode_unicode=True):
            return lines

    monkeypatch.setattr(client.requests, "post", lambda *a, **k: FakeStream())
    assert "".join(client.stream_chat([{"role": "user", "content": "hi"}])) == "你好"