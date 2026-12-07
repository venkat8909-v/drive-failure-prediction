"""Thin HTTP client for the Streamlit dashboard; talks ONLY to the FastAPI service."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx
import streamlit as st


@dataclass
class ApiError:
    """A friendly error object returned instead of raising, so pages can render a message."""

    message: str


def _base_url() -> str:
    return st.session_state.get("api_url", "http://localhost:8000")


@st.cache_data(ttl=60)
def get(path: str, params: dict[str, Any] | None = None) -> dict | list | ApiError:
    """GET a JSON endpoint from the API, caching for 60 seconds."""
    try:
        response = httpx.get(f"{_base_url()}{path}", params=params, timeout=10.0)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        try:
            detail = exc.response.json().get("detail", exc.response.text)
        except Exception:
            detail = exc.response.text
        return ApiError(f"{exc.response.status_code}: {detail}")
    except httpx.RequestError as exc:
        return ApiError(f"Could not reach the API: {exc}")


def post(path: str, json_body: dict[str, Any]) -> dict | ApiError:
    """POST a JSON body to the API (not cached: scoring requests are not idempotent)."""
    try:
        response = httpx.post(f"{_base_url()}{path}", json=json_body, timeout=10.0)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        try:
            detail = exc.response.json().get("detail", exc.response.text)
        except Exception:
            detail = exc.response.text
        return ApiError(f"{exc.response.status_code}: {detail}")
    except httpx.RequestError as exc:
        return ApiError(f"Could not reach the API: {exc}")


def _genai_base_url() -> str:
    return st.session_state.get("genai_api_url", "http://localhost:8600")


def get_narrative(kind: str, data: dict) -> str | ApiError:
    """POST already-fetched dashboard data to the Gen AI service (genai_chatbot/) for a plain-
    English summary. Not cached: callers should gate this behind a button, not call it on every
    page render."""
    try:
        response = httpx.post(f"{_genai_base_url()}/narrate/{kind}", json={"data": data}, timeout=30.0)
        response.raise_for_status()
        return response.json().get("narrative", "")
    except httpx.HTTPStatusError as exc:
        try:
            detail = exc.response.json().get("detail", exc.response.text)
        except Exception:
            detail = exc.response.text
        return ApiError(f"{exc.response.status_code}: {detail}")
    except httpx.RequestError as exc:
        return ApiError(f"Could not reach the Gen AI service: {exc}")
