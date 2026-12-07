"""Tests for genai_chatbot/narrate.py - verifies prompt construction and the deterministic
template fallback when Gemini fails. Requires google-genai to be importable; skips cleanly if
not installed in the active interpreter (it lives in genai_chatbot/'s own isolated venv).
"""

from __future__ import annotations

import pytest

pytest.importorskip("google.genai")

from genai_chatbot import narrate  # noqa: E402


class _FakeResponse:
    def __init__(self, text):
        self.text = text


class _FakeModels:
    def __init__(self, text):
        self._text = text
        self.last_call = None

    def generate_content(self, *, model, contents, config):
        self.last_call = {"model": model, "contents": contents, "config": config}
        return _FakeResponse(self._text)


class _FakeClient:
    def __init__(self, text):
        self.models = _FakeModels(text)


def test_narrate_returns_gemini_text_on_success(monkeypatch):
    fake_client = _FakeClient("This drive is at elevated risk due to rising SMART 5 reallocations.")
    monkeypatch.setattr(narrate, "get_client", lambda: fake_client)

    text, source = narrate.narrate("feature-importance", {"risk_score": 0.8, "top_contributors": ["smart_5_raw"]})

    assert source == "gemini"
    assert "elevated risk" in text
    assert fake_client.models.last_call["model"]


def test_narrate_falls_back_to_template_on_gemini_error(monkeypatch):
    def _raise_client():
        raise RuntimeError("no api key")

    monkeypatch.setattr(narrate, "get_client", _raise_client)

    text, source = narrate.narrate("drift", {"status": "stable", "reason": "ok"})

    assert source == "fallback_template"
    assert "AI summary unavailable" in text


def test_narrate_rejects_unknown_kind():
    with pytest.raises(ValueError):
        narrate.narrate("not-a-real-kind", {})
