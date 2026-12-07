"""Chatbot-only defaults. Fully standalone - never reads or writes the project's config.yaml."""

from __future__ import annotations

from pathlib import Path

CHATBOT_ROOT = Path(__file__).resolve().parent

DATA_DIR = CHATBOT_ROOT / "data"
INTENTS_PATH = DATA_DIR / "intents.json"

MODELS_DIR = CHATBOT_ROOT / "models"
SIMPLE_MODEL_PATH = MODELS_DIR / "intent_simple.keras"
LSTM_MODEL_PATH = MODELS_DIR / "intent_lstm.keras"
VOCAB_PATH = MODELS_DIR / "vectorizer_vocab.json"
TOKENIZER_PATH = MODELS_DIR / "tokenizer.json"
LABEL_CLASSES_PATH = MODELS_DIR / "label_classes.json"

REPORTS_DIR = CHATBOT_ROOT / "reports"
TRAINING_REPORT_PATH = REPORTS_DIR / "training_report.json"
FIGURES_DIR = REPORTS_DIR / "figures"

DEFAULT_API_URL = "http://localhost:8000"
DEFAULT_TOP_K = 10
DEFAULT_CONFIDENCE_THRESHOLD = 0.6
DEFAULT_HISTORY_DAYS = 30

# LSTM tokenizer/padding settings (must match between training and inference).
MAX_VOCAB_SIZE = 1000
MAX_SEQUENCE_LENGTH = 20
