"""Tests for chatbot/nlu.py and nlu_preprocessing.py - requires the optional chatbot deps
(tensorflow, nltk) and trained artifacts. Skips cleanly if either is missing, so the existing
test suite (`pytest`) stays green without them.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("tensorflow")
pytest.importorskip("nltk")

from chatbot import nlu, settings  # noqa: E402
from chatbot.nlu_preprocessing import tokenize  # noqa: E402

if not nlu.artifacts_available():
    pytest.skip("chatbot models not trained yet - run `python chatbot/train.py` first", allow_module_level=True)


def test_tokenize_lowercases_and_strips_punctuation():
    tokens = tokenize("How many HDDs are going to FAIL?!")
    assert "how" in tokens
    assert all(tok.islower() for tok in tokens)
    assert "?" not in "".join(tokens)


@pytest.mark.parametrize("variant", ["simple", "lstm"])
def test_predict_intent_returns_valid_label_and_confidence(variant):
    intent, confidence = nlu.predict_intent("hello there", variant=variant)
    labels = set(json.loads(settings.LABEL_CLASSES_PATH.read_text(encoding="utf-8")))
    assert intent in labels
    assert 0.0 <= confidence <= 1.0


@pytest.mark.parametrize("variant", ["simple", "lstm"])
def test_predict_intent_recognizes_count_failures(variant):
    intent, _confidence = nlu.predict_intent("how many drives are going to fail", variant=variant)
    assert intent == "count_failures"


@pytest.mark.parametrize("variant", ["simple", "lstm"])
def test_predict_intent_recognizes_greeting(variant):
    intent, _confidence = nlu.predict_intent("hello", variant=variant)
    assert intent == "greeting"
