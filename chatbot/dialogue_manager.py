"""Maps (intent, entities) to the existing FastAPI endpoints and returns a structured result
dict ready for chatbot/responses.py to render. Only ever issues read-only GET calls (one POST
path exists in the API for /score but the chatbot never calls it - no mutation of model state).
"""

from __future__ import annotations

from collections import Counter

from chatbot import api_client
from chatbot.settings import DEFAULT_HISTORY_DAYS, DEFAULT_TOP_K

SMALLTALK_TAGS = {"greeting", "goodbye", "thanks", "help", "fallback"}
LOCATION_SAMPLE_SIZE = 200
AGGREGATE_SAMPLE_SIZE = 1000


def _replacement_list(base_url: str, top_k: int, date: str | None) -> dict | api_client.ApiError:
    params: dict = {"top_k": top_k}
    if date and date != "latest":
        params["date"] = date
    return api_client.get("/replacement-list", params=params, base_url=base_url)


def _handle_count_failures(entities: dict, base_url: str) -> dict:
    result = _replacement_list(base_url, AGGREGATE_SAMPLE_SIZE, entities.get("date"))
    if isinstance(result, api_client.ApiError):
        return {"ok": False, "error": result.message}
    info = api_client.get("/model-info", base_url=base_url)
    rows = result["rows"]
    flagged_count = sum(1 for row in rows if row["flagged"])
    return {
        "ok": True,
        "flagged_count": flagged_count,
        "total_count": len(rows),
        "date": result["date"],
        "threshold": None if isinstance(info, api_client.ApiError) else info.get("threshold"),
        "horizon_days": None if isinstance(info, api_client.ApiError) else info.get("horizon_days"),
    }


def _handle_list_top_risk_drives(entities: dict, base_url: str) -> dict:
    top_k = entities.get("top_k") or DEFAULT_TOP_K
    result = _replacement_list(base_url, top_k, entities.get("date"))
    if isinstance(result, api_client.ApiError):
        return {"ok": False, "error": result.message}
    return {"ok": True, "rows": result["rows"], "top_k": top_k, "date": result["date"]}


def _handle_drive_lookup(entities: dict, base_url: str) -> dict:
    serial = entities.get("serial_number")
    if not serial:
        return {"ok": False, "error": "I need a drive serial number to look that up."}

    history = api_client.get(f"/drives/{serial}/history", params={"days": DEFAULT_HISTORY_DAYS}, base_url=base_url)
    if isinstance(history, api_client.ApiError):
        return {"ok": False, "error": history.message}

    risk_score, flagged, top_contributors = None, None, []
    replacement = _replacement_list(base_url, AGGREGATE_SAMPLE_SIZE, None)
    if not isinstance(replacement, api_client.ApiError):
        match = next((row for row in replacement["rows"] if row["serial_number"] == serial), None)
        if match:
            risk_score, flagged, top_contributors = match["risk_score"], match["flagged"], match["top_contributors"]

    return {
        "ok": True,
        "serial_number": serial,
        "risk_score": risk_score,
        "flagged": flagged,
        "top_contributors": top_contributors,
        "history": history["history"],
    }


def _handle_model_info(base_url: str) -> dict:
    info = api_client.get("/model-info", base_url=base_url)
    if isinstance(info, api_client.ApiError):
        return {"ok": False, "error": info.message}
    return {"ok": True, **info}


def _handle_feature_importance(entities: dict, base_url: str) -> dict:
    serial = entities.get("serial_number")
    if serial:
        replacement = _replacement_list(base_url, AGGREGATE_SAMPLE_SIZE, None)
        if isinstance(replacement, api_client.ApiError):
            return {"ok": False, "error": replacement.message}
        match = next((row for row in replacement["rows"] if row["serial_number"] == serial), None)
        if not match:
            return {"ok": False, "error": f"Drive {serial} was not found in the current replacement list."}
        return {"ok": True, "serial_number": serial, "top_features": ", ".join(match["top_contributors"]), "top_k": 1}

    top_k = entities.get("top_k") or DEFAULT_TOP_K
    result = _replacement_list(base_url, top_k, entities.get("date"))
    if isinstance(result, api_client.ApiError):
        return {"ok": False, "error": result.message}
    counts = Counter(feat for row in result["rows"] for feat in row["top_contributors"])
    top_features = [feat for feat, _ in counts.most_common(5)]
    return {"ok": True, "top_features": ", ".join(top_features) or "none available", "top_k": top_k}


def _handle_location_risk(entities: dict, base_url: str) -> dict:
    top_k = entities.get("top_k") or LOCATION_SAMPLE_SIZE
    result = _replacement_list(base_url, top_k, entities.get("date"))
    if isinstance(result, api_client.ApiError):
        return {"ok": False, "error": result.message}
    flagged_rows = [row for row in result["rows"] if row["flagged"]]
    vault_counts = Counter(row["vault_id"] for row in flagged_rows if row["vault_id"])
    pod_counts = Counter(row["pod_id"] for row in flagged_rows if row["pod_id"])
    top_vault = vault_counts.most_common(1)[0][0] if vault_counts else "unknown"
    top_pod = pod_counts.most_common(1)[0][0] if pod_counts else "unknown"
    return {"ok": True, "top_vault": top_vault, "top_pod": top_pod, "top_k": top_k}


def _handle_drift_check(base_url: str) -> dict:
    result = api_client.get("/drift-status", base_url=base_url)
    if isinstance(result, api_client.ApiError):
        return {"ok": False, "error": result.message}
    return {"ok": True, **result}


def _handle_model_performance(base_url: str) -> dict:
    result = api_client.get("/performance", base_url=base_url)
    if isinstance(result, api_client.ApiError):
        return {"ok": False, "error": result.message}
    return {"ok": True, **result}


def handle(intent: str, entities: dict, base_url: str) -> dict:
    """Dispatch an intent + extracted entities to the matching API call(s)."""
    if intent in SMALLTALK_TAGS:
        return {"ok": True}

    handlers = {
        "count_failures": lambda: _handle_count_failures(entities, base_url),
        "list_top_risk_drives": lambda: _handle_list_top_risk_drives(entities, base_url),
        "drive_lookup": lambda: _handle_drive_lookup(entities, base_url),
        "model_info": lambda: _handle_model_info(base_url),
        "feature_importance": lambda: _handle_feature_importance(entities, base_url),
        "location_risk": lambda: _handle_location_risk(entities, base_url),
        "drift_check": lambda: _handle_drift_check(base_url),
        "model_performance": lambda: _handle_model_performance(base_url),
    }
    handler = handlers.get(intent)
    if handler is None:
        return {"ok": False, "error": f"Unknown intent: {intent}"}
    return handler()
