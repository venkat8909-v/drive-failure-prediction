"""Tests for chatbot/dialogue_manager.py - intent -> API call mapping, with api_client mocked.
No tensorflow/nltk required (dialogue_manager only depends on httpx via chatbot.api_client).
"""

from __future__ import annotations

from chatbot import api_client, dialogue_manager

BASE_URL = "http://fake-api"

REPLACEMENT_ROWS = [
    {
        "serial_number": "SERIAL001",
        "model": "TOSHIBA MG08ACA16TEY",
        "date": "2026-03-31",
        "risk_score": 0.9,
        "flagged": True,
        "vault_id": "2020",
        "pod_id": "14",
        "pod_slot_num": None,
        "top_contributors": ["smart_5_raw", "smart_198_raw"],
    },
    {
        "serial_number": "SERIAL002",
        "model": "TOSHIBA MG08ACA16TEY",
        "date": "2026-03-31",
        "risk_score": 0.2,
        "flagged": False,
        "vault_id": "2021",
        "pod_id": "15",
        "pod_slot_num": None,
        "top_contributors": ["smart_9_raw"],
    },
]

MODEL_INFO = {
    "model_name": "RandomForest",
    "active_drive_model": "TOSHIBA MG08ACA16TEY",
    "train_period": "Q3 2025",
    "validation_period": "Q4 2025",
    "test_period": "Q1 2026",
    "threshold": 0.1508,
    "horizon_days": 30,
}


def _fake_get_factory(routes: dict):
    def _fake_get(path, params=None, base_url=None):
        return routes[path]

    return _fake_get


def test_count_failures_counts_flagged_rows(monkeypatch):
    routes = {
        "/replacement-list": {"date": "2026-03-31", "top_k": 1000, "rows": REPLACEMENT_ROWS},
        "/model-info": MODEL_INFO,
    }
    monkeypatch.setattr(api_client, "get", _fake_get_factory(routes))

    result = dialogue_manager.handle("count_failures", {"date": None}, BASE_URL)

    assert result["ok"] is True
    assert result["flagged_count"] == 1
    assert result["total_count"] == 2
    assert result["threshold"] == 0.1508


def test_count_failures_propagates_api_error(monkeypatch):
    monkeypatch.setattr(api_client, "get", lambda path, params=None, base_url=None: api_client.ApiError("boom"))

    result = dialogue_manager.handle("count_failures", {"date": None}, BASE_URL)

    assert result["ok"] is False
    assert "boom" in result["error"]


def test_list_top_risk_drives_uses_entity_top_k(monkeypatch):
    captured = {}

    def _fake_get(path, params=None, base_url=None):
        captured["path"] = path
        captured["params"] = params
        return {"date": "2026-03-31", "top_k": params["top_k"], "rows": REPLACEMENT_ROWS}

    monkeypatch.setattr(api_client, "get", _fake_get)

    result = dialogue_manager.handle("list_top_risk_drives", {"top_k": 5, "date": None}, BASE_URL)

    assert captured["path"] == "/replacement-list"
    assert captured["params"]["top_k"] == 5
    assert result["ok"] is True
    assert result["rows"] == REPLACEMENT_ROWS


def test_drive_lookup_without_serial_fails_gracefully(monkeypatch):
    result = dialogue_manager.handle("drive_lookup", {"serial_number": None}, BASE_URL)
    assert result["ok"] is False


def test_drive_lookup_merges_history_and_replacement_list(monkeypatch):
    routes = {
        "/drives/SERIAL001/history": {
            "serial_number": "SERIAL001",
            "days": 30,
            "history": [{"date": "2026-03-31", "smart_5_raw": 1.0}],
        },
        "/replacement-list": {"date": "2026-03-31", "top_k": 1000, "rows": REPLACEMENT_ROWS},
    }
    monkeypatch.setattr(api_client, "get", _fake_get_factory(routes))

    result = dialogue_manager.handle("drive_lookup", {"serial_number": "SERIAL001"}, BASE_URL)

    assert result["ok"] is True
    assert result["risk_score"] == 0.9
    assert result["flagged"] is True
    assert len(result["history"]) == 1


def test_model_info_passthrough(monkeypatch):
    monkeypatch.setattr(api_client, "get", lambda path, params=None, base_url=None: MODEL_INFO)

    result = dialogue_manager.handle("model_info", {}, BASE_URL)

    assert result["ok"] is True
    assert result["active_drive_model"] == "TOSHIBA MG08ACA16TEY"


def test_feature_importance_aggregates_across_rows(monkeypatch):
    routes = {"/replacement-list": {"date": "2026-03-31", "top_k": 10, "rows": REPLACEMENT_ROWS}}
    monkeypatch.setattr(api_client, "get", _fake_get_factory(routes))

    result = dialogue_manager.handle("feature_importance", {"serial_number": None, "top_k": None}, BASE_URL)

    assert result["ok"] is True
    assert "smart_5_raw" in result["top_features"]


def test_location_risk_ranks_vault_and_pod(monkeypatch):
    routes = {"/replacement-list": {"date": "2026-03-31", "top_k": 200, "rows": REPLACEMENT_ROWS}}
    monkeypatch.setattr(api_client, "get", _fake_get_factory(routes))

    result = dialogue_manager.handle("location_risk", {"top_k": None}, BASE_URL)

    assert result["ok"] is True
    assert result["top_vault"] == "2020"
    assert result["top_pod"] == "14"


def test_drift_check_passthrough(monkeypatch):
    drift_result = {"status": "retrain", "reason": "PSI exceeded", "psi_table": []}
    monkeypatch.setattr(api_client, "get", lambda path, params=None, base_url=None: drift_result)

    result = dialogue_manager.handle("drift_check", {}, BASE_URL)

    assert result["ok"] is True
    assert result["status"] == "retrain"


def test_model_performance_passthrough(monkeypatch):
    perf_result = {
        "validation_metrics": {"pr_auc": 0.071},
        "test_metrics": {"pr_auc": 0.188},
        "validation_scores": None,
        "cost_missed_failure": 50000,
        "cost_false_alarm": 2000,
        "alert_budget_k": 50,
    }
    monkeypatch.setattr(api_client, "get", lambda path, params=None, base_url=None: perf_result)

    result = dialogue_manager.handle("model_performance", {}, BASE_URL)

    assert result["ok"] is True
    assert result["cost_missed_failure"] == 50000


def test_smalltalk_intents_skip_api_calls(monkeypatch):
    def _fail(*args, **kwargs):
        raise AssertionError("smalltalk intents must not call the API")

    monkeypatch.setattr(api_client, "get", _fail)

    for tag in ["greeting", "goodbye", "thanks", "help", "fallback"]:
        result = dialogue_manager.handle(tag, {}, BASE_URL)
        assert result == {"ok": True}
