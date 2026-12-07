"""Tests for genai_chatbot/tools.py - arg validation/clamping and correct mapping of each Gemini
tool function to the underlying chatbot.api_client call. No tensorflow/google-genai required:
tools.py only depends on chatbot.api_client (httpx).
"""

from __future__ import annotations

from chatbot import api_client

from genai_chatbot import tools

BASE_URL = "http://fake-api"


def test_get_replacement_list_clamps_top_k_and_forwards_date(monkeypatch):
    captured = {}

    def fake_get(path, params=None, base_url=None):
        captured["path"] = path
        captured["params"] = params
        return {"date": "2026-03-31", "top_k": 5000, "rows": [{"serial_number": "S1"}]}

    monkeypatch.setattr(api_client, "get", fake_get)

    result = tools.get_replacement_list(top_k=99999, date="2026-03-31")

    assert captured["path"] == "/replacement-list"
    assert captured["params"]["top_k"] == 1000  # clamped to the max
    assert captured["params"]["date"] == "2026-03-31"
    assert result["rows"] == [{"serial_number": "S1"}]


def test_get_replacement_list_ignores_relative_date_words(monkeypatch):
    captured = {}

    def fake_get(path, params=None, base_url=None):
        captured["params"] = params
        return {"date": "2026-03-31", "top_k": 10, "rows": []}

    monkeypatch.setattr(api_client, "get", fake_get)

    tools.get_replacement_list(top_k=10, date="latest")

    assert "date" not in captured["params"]


def test_get_replacement_list_propagates_api_error(monkeypatch):
    monkeypatch.setattr(api_client, "get", lambda path, params=None, base_url=None: api_client.ApiError("boom"))

    result = tools.get_replacement_list()

    assert result == {"error": "boom"}


def test_get_drive_history_rejects_invalid_serial_without_calling_api(monkeypatch):
    called = {"count": 0}

    def fake_get(path, params=None, base_url=None):
        called["count"] += 1
        return {}

    monkeypatch.setattr(api_client, "get", fake_get)

    result = tools.get_drive_history(serial_number="!!!", days=30)

    assert "error" in result
    assert called["count"] == 0


def test_get_drive_history_clamps_days_and_calls_correct_path(monkeypatch):
    captured = {}

    def fake_get(path, params=None, base_url=None):
        captured["path"] = path
        captured["params"] = params
        return {"serial_number": "ABC12345", "days": 365, "history": []}

    monkeypatch.setattr(api_client, "get", fake_get)

    tools.get_drive_history(serial_number="ABC12345", days=9999)

    assert captured["path"] == "/drives/ABC12345/history"
    assert captured["params"]["days"] == 365


def test_get_model_info_and_performance_and_drift_forward_directly(monkeypatch):
    monkeypatch.setattr(api_client, "get", lambda path, params=None, base_url=None: {"path": path})

    assert tools.get_model_info() == {"path": "/model-info"}
    assert tools.get_model_performance() == {"path": "/performance"}
    assert tools.get_drift_status() == {"path": "/drift-status"}


def test_all_tools_registered_by_name():
    assert set(tools.BY_NAME) == {
        "get_replacement_list",
        "get_model_info",
        "get_drive_history",
        "get_drift_status",
        "get_model_performance",
    }
