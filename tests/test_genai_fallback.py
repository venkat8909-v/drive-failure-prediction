"""Tests for genai_chatbot/fallback.py - verifies the TRUE fallback path (legacy TensorFlow
classifier) actually runs and always carries a visible fallback citation. Requires tensorflow/
nltk and trained chatbot artifacts; skips cleanly if either is missing (same pattern as
tests/test_chatbot_nlu.py).
"""

from __future__ import annotations

import pytest

pytest.importorskip("tensorflow")
pytest.importorskip("nltk")

from chatbot import nlu  # noqa: E402

if not nlu.artifacts_available():
    pytest.skip("chatbot models not trained yet - run `python chatbot/train.py` first", allow_module_level=True)

from chatbot import api_client  # noqa: E402

from genai_chatbot import fallback  # noqa: E402


def test_fallback_answer_includes_citation_for_greeting():
    result = fallback.answer("hello there")

    assert result["source"] == "fallback"
    assert any("Gemini was unavailable" in c for c in result["citations"])
    assert result["answer"]


def test_fallback_answer_calls_dialogue_manager_for_business_intent(monkeypatch):
    monkeypatch.setattr(
        api_client,
        "get",
        lambda path, params=None, base_url=None: {
            "date": "2026-03-31",
            "top_k": 1000,
            "rows": [],
        }
        if path == "/replacement-list"
        else {"model_name": "RandomForest", "threshold": 0.15, "horizon_days": 30},
    )

    result = fallback.answer("how many drives are going to fail")

    assert result["source"] == "fallback"
    assert result["intent"] == "count_failures"
    assert "Gemini" in result["citations"][0]
