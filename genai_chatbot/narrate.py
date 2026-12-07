"""Single-turn narrative generation for the main dashboard: turns already-fetched structured
JSON (SHAP top-contributors, drift PSI table, performance metrics) into a short plain-English
summary. No tool-calling here - the dashboard already fetched the data, so Gemini has nothing to
look up; this just explains numbers the user is already looking at.
"""

from __future__ import annotations

import json

from google.genai import types

from genai_chatbot import settings
from genai_chatbot.gemini_client import GeminiUnavailableError, get_client

_SYSTEM_INSTRUCTIONS = {
    "feature-importance": (
        "You explain hard-drive failure-risk predictions to a non-technical operations reader. "
        "You are given a risk score and a list of SHAP-derived top contributing SMART features "
        "(names only - no magnitude or direction is available, so do not invent one). Write 2-3 "
        "plain-English sentences."
    ),
    "drift": (
        "You explain data-drift monitoring results for a deployed ML model. You are given a "
        "drift status, a reason, and a per-feature Population Stability Index (PSI) table. Write "
        "2-3 plain-English sentences about what it means operationally."
    ),
    "performance": (
        "You explain validation/test performance metrics for a hard-drive failure prediction "
        "model to a non-technical reader. Write 2-3 plain-English sentences, mentioning the "
        "precision/recall trade-off if both are present."
    ),
}

_FALLBACK_PREFIX = "AI summary unavailable (Gemini could not be reached). Raw data: "


def narrate(kind: str, data: dict) -> tuple[str, str]:
    """Return (narrative_text, source) where source is 'gemini' or 'fallback_template'."""
    instruction = _SYSTEM_INSTRUCTIONS.get(kind)
    if instruction is None:
        raise ValueError(f"Unknown narrate kind: {kind!r}. Must be one of {sorted(_SYSTEM_INSTRUCTIONS)}.")

    try:
        client = get_client()
        config = types.GenerateContentConfig(system_instruction=instruction, temperature=0.2)
        response = client.models.generate_content(
            model=settings.GEMINI_MODEL,
            contents=json.dumps(data, default=str),
            config=config,
        )
        if not response.text:
            raise GeminiUnavailableError("Empty response from Gemini.")
        return response.text, "gemini"
    except Exception:
        return _FALLBACK_PREFIX + json.dumps(data, default=str)[:500], "fallback_template"
