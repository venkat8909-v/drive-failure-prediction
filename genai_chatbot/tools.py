"""Tool functions exposed to Gemini via function-calling. Each wraps one existing read-only
main-API endpoint and validates/clamps Gemini's arguments before calling it - the model's
function-call arguments are treated as untrusted input, same as any other external caller.

Reuses chatbot/api_client.py (httpx GET/POST + ApiError) instead of writing a new HTTP client.
"""

from __future__ import annotations

import re

from chatbot import api_client

from genai_chatbot import settings

_SERIAL_RE = re.compile(r"^[A-Za-z0-9]{6,20}$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _clamp_top_k(top_k: int, maximum: int = 1000) -> int:
    try:
        value = int(top_k)
    except (TypeError, ValueError):
        value = settings.DEFAULT_TOP_K
    return max(1, min(value, maximum))


def _clean_date(date: str | None) -> str | None:
    if not date or date == "latest":
        return None
    return date if _DATE_RE.match(date) else None


def get_replacement_list(top_k: int = 10, date: str | None = None) -> dict:
    """Get the ranked list of hard drives most at risk of failing within the prediction horizon.

    Args:
        top_k: how many drives to return, between 1 and 1000.
        date: an ISO date such as "2026-03-31", or omit it (or pass "latest") for the most recent
            date with data.
    """
    params: dict = {"top_k": _clamp_top_k(top_k)}
    cleaned_date = _clean_date(date)
    if cleaned_date:
        params["date"] = cleaned_date
    result = api_client.get("/replacement-list", params=params, base_url=settings.DEFAULT_MAIN_API_URL)
    if isinstance(result, api_client.ApiError):
        return {"error": result.message}
    rows = result.get("rows", [])[: settings.MAX_TOOL_RESULT_ROWS]
    return {"date": result.get("date"), "top_k": result.get("top_k"), "rows": rows}


def get_model_info() -> dict:
    """Get metadata about the deployed prediction model: model name, active drive model, train/
    validation/test periods, the frozen decision threshold, and the prediction horizon in days.
    """
    result = api_client.get("/model-info", base_url=settings.DEFAULT_MAIN_API_URL)
    if isinstance(result, api_client.ApiError):
        return {"error": result.message}
    return result


def get_drive_history(serial_number: str, days: int = 30) -> dict:
    """Get recent SMART-attribute history for one specific hard drive.

    Args:
        serial_number: the drive's serial number - letters and digits only, 6-20 characters.
        days: how many days of history to return, between 1 and 365.
    """
    if not _SERIAL_RE.match(serial_number or ""):
        return {"error": "serial_number must be an alphanumeric token 6-20 characters long."}
    try:
        clamped_days = max(1, min(int(days), 365))
    except (TypeError, ValueError):
        clamped_days = settings.DEFAULT_HISTORY_DAYS
    result = api_client.get(
        f"/drives/{serial_number}/history", params={"days": clamped_days}, base_url=settings.DEFAULT_MAIN_API_URL
    )
    if isinstance(result, api_client.ApiError):
        return {"error": result.message}
    return result


def get_drift_status() -> dict:
    """Get the current data-drift status (stable, warning, or retrain) plus the per-feature
    Population Stability Index (PSI) table."""
    result = api_client.get("/drift-status", base_url=settings.DEFAULT_MAIN_API_URL)
    if isinstance(result, api_client.ApiError):
        return {"error": result.message}
    return result


def get_model_performance() -> dict:
    """Get validation and test performance metrics (precision, recall, cost, alerts/day) for the
    deployed prediction model."""
    result = api_client.get("/performance", base_url=settings.DEFAULT_MAIN_API_URL)
    if isinstance(result, api_client.ApiError):
        return {"error": result.message}
    return result


ALL_TOOLS = [get_replacement_list, get_model_info, get_drive_history, get_drift_status, get_model_performance]
BY_NAME = {fn.__name__: fn for fn in ALL_TOOLS}
