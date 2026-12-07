"""Gen AI chatbot settings. Isolated from chatbot/settings.py and the project's config.yaml -
loads its own .env for the Gemini API key.
"""

from __future__ import annotations

import os
from pathlib import Path

GENAI_ROOT = Path(__file__).resolve().parent

try:
    from dotenv import load_dotenv

    load_dotenv(GENAI_ROOT / ".env")
except ImportError:
    pass  # python-dotenv not installed in this interpreter; GEMINI_API_KEY can still come from the real env

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
# "-latest" aliases auto-resolve to whatever Google currently recommends, avoiding repeated
# breakage as pinned version numbers (e.g. gemini-2.5-flash) get deprecated for new users.
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-flash-latest")

DEFAULT_MAIN_API_URL = os.environ.get("MAIN_API_URL", "http://localhost:8000")
DEFAULT_GENAI_API_URL = os.environ.get("GENAI_API_URL", "http://localhost:8600")

DEFAULT_HISTORY_DAYS = 30
DEFAULT_TOP_K = 10
MAX_TOOL_RESULT_ROWS = 50  # cap rows sent back to Gemini per tool call, to control token usage
REQUEST_TIMEOUT_SECONDS = 30.0
MAX_TOOL_ROUNDS = 5  # hard cap on tool-call round-trips per user turn, to prevent runaway loops
