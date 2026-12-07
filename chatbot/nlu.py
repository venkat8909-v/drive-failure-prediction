"""Inference wrapper for the trained intent classifiers. Loads artifacts produced by
chatbot/train.py and exposes predict_intent(text, variant) for the dialogue layer.
"""

from __future__ import annotations

import json
from functools import lru_cache

import numpy as np

from chatbot import settings
from chatbot.nlu_preprocessing import bow_vector, texts_to_padded_sequences, tokenize

VARIANTS = ("simple", "lstm")


@lru_cache(maxsize=1)
def _load_label_classes() -> list[str]:
    return json.loads(settings.LABEL_CLASSES_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _load_simple_model():
    from tensorflow import keras

    model = keras.models.load_model(settings.SIMPLE_MODEL_PATH)
    vocab = json.loads(settings.VOCAB_PATH.read_text(encoding="utf-8"))
    return model, vocab


@lru_cache(maxsize=1)
def _load_lstm_model():
    from tensorflow import keras
    from tensorflow.keras.preprocessing.text import tokenizer_from_json

    model = keras.models.load_model(settings.LSTM_MODEL_PATH)
    tokenizer = tokenizer_from_json(settings.TOKENIZER_PATH.read_text(encoding="utf-8"))
    return model, tokenizer


def artifacts_available() -> bool:
    """Whether chatbot/train.py has been run (used by the UI to show a helpful message)."""
    return settings.SIMPLE_MODEL_PATH.exists() and settings.LSTM_MODEL_PATH.exists()


def predict_intent(text: str, variant: str = "simple") -> tuple[str, float]:
    """Return (predicted_intent, confidence) for one user utterance."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant: {variant}. Must be one of {VARIANTS}")

    tokens = tokenize(text)
    labels = _load_label_classes()

    if variant == "simple":
        model, vocab = _load_simple_model()
        x = bow_vector(tokens, vocab).reshape(1, -1)
    else:
        model, tokenizer = _load_lstm_model()
        x = texts_to_padded_sequences(tokenizer, [tokens], settings.MAX_SEQUENCE_LENGTH)

    probs = model.predict(x, verbose=0)[0]
    best_idx = int(np.argmax(probs))
    return labels[best_idx], float(probs[best_idx])
