"""Standalone HTTP client for the chatbot - talks ONLY to the existing FastAPI service (read-only
GETs plus the existing /score POST), independent of app/ui/api_client.py so this folder has zero
import dependency on app/.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx

from chatbot.settings import DEFAULT_API_URL


@dataclass
class ApiError:
    """A friendly error object returned instead of raising, so the dialogue manager can reply gracefully."""

    message: str


def get(path: str, params: dict[str, Any] | None = None, base_url: str = DEFAULT_API_URL) -> dict | list | ApiError:
    try:
        response = httpx.get(f"{base_url}{path}", params=params, timeout=10.0)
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


def post(path: str, json_body: dict[str, Any], base_url: str = DEFAULT_API_URL) -> dict | ApiError:
    try:
        response = httpx.post(f"{base_url}{path}", json=json_body, timeout=10.0)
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
