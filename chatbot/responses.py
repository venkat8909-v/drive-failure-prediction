"""Template-based natural-language generation (deliberately NOT generative text - every answer
is a filled-in template, which is the point: contrast with how an LLM would generate this).
"""

from __future__ import annotations

import json
import random

from chatbot import settings

_INTENTS = json.loads(settings.INTENTS_PATH.read_text(encoding="utf-8"))["intents"]
_TEMPLATES = {intent["tag"]: intent["responses"] for intent in _INTENTS}

FALLBACK_LOW_CONFIDENCE = (
    "I'm not confident I understood that (confidence below threshold). Try asking about failure "
    "counts, top at-risk drives, a specific drive, model info, drift status, or model performance."
)


def _error_message(context: dict) -> str:
    return f"Sorry, I couldn't get that: {context.get('error', 'unknown error')}"


def _render_count_failures(context: dict) -> str:
    template = _TEMPLATES["count_failures"][0]
    return template.format(
        flagged_count=context["flagged_count"],
        total_count=context["total_count"],
        date=context["date"],
        horizon_days=context["horizon_days"],
        threshold=f"{context['threshold']:.4f}" if context["threshold"] is not None else "n/a",
    )


def _render_list_top_risk_drives(context: dict) -> str:
    header = _TEMPLATES["list_top_risk_drives"][0].format(top_k=context["top_k"], date=context["date"])
    lines = [header, "", "| Serial | Model | Risk Score | Flagged | Vault | Pod |", "|---|---|---|---|---|---|"]
    for row in context["rows"]:
        lines.append(
            f"| {row['serial_number']} | {row['model']} | {row['risk_score']:.4f} | "
            f"{row['flagged']} | {row['vault_id'] or '-'} | {row['pod_id'] or '-'} |"
        )
    return "\n".join(lines)


def _render_drive_lookup(context: dict) -> str:
    template = _TEMPLATES["drive_lookup"][0]
    if context["risk_score"] is None:
        risk_part = "This drive is not in the current top-ranked replacement list (likely low risk)."
    else:
        risk_part = template.format(
            serial_number=context["serial_number"],
            risk_score=f"{context['risk_score']:.4f}",
            flagged=context["flagged"],
            top_contributors=", ".join(context["top_contributors"]) or "none",
        )
    history_note = f" I have {len(context['history'])} days of SMART history for this drive."
    return risk_part + history_note


def _render_model_info(context: dict) -> str:
    template = _TEMPLATES["model_info"][0]
    threshold = context.get("threshold")
    return template.format(
        active_drive_model=context["active_drive_model"],
        model_name=context["model_name"],
        train_period=context["train_period"],
        validation_period=context["validation_period"],
        test_period=context["test_period"],
        threshold=f"{threshold:.4f}" if threshold is not None else "not frozen",
        horizon_days=context["horizon_days"],
    )


def _render_feature_importance(context: dict) -> str:
    template = _TEMPLATES["feature_importance"][0]
    return template.format(top_k=context["top_k"], top_features=context["top_features"])


def _render_location_risk(context: dict) -> str:
    template = _TEMPLATES["location_risk"][0]
    return template.format(top_vault=context["top_vault"], top_pod=context["top_pod"], top_k=context["top_k"])


def _render_drift_check(context: dict) -> str:
    template = _TEMPLATES["drift_check"][0]
    return template.format(status=context["status"], reason=context["reason"])


def _render_model_performance(context: dict) -> str:
    template = _TEMPLATES["model_performance"][0]
    return template.format(
        validation_metrics=json.dumps(context.get("validation_metrics", {})),
        test_metrics=json.dumps(context.get("test_metrics")) if context.get("test_metrics") else "not available",
        cost_missed_failure=context["cost_missed_failure"],
        cost_false_alarm=context["cost_false_alarm"],
        alert_budget_k=context["alert_budget_k"],
    )


_RENDERERS = {
    "count_failures": _render_count_failures,
    "list_top_risk_drives": _render_list_top_risk_drives,
    "drive_lookup": _render_drive_lookup,
    "model_info": _render_model_info,
    "feature_importance": _render_feature_importance,
    "location_risk": _render_location_risk,
    "drift_check": _render_drift_check,
    "model_performance": _render_model_performance,
}


def render(intent: str, context: dict) -> str:
    """Turn (intent, dialogue_manager result) into a natural-language reply string."""
    if intent in ("greeting", "goodbye", "thanks", "help", "fallback"):
        return random.choice(_TEMPLATES[intent])

    if not context.get("ok", False):
        return _error_message(context)

    renderer = _RENDERERS.get(intent)
    if renderer is None:
        return random.choice(_TEMPLATES.get("fallback", [FALLBACK_LOW_CONFIDENCE]))
    return renderer(context)
