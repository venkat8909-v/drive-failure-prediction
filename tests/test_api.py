"""Tests for the FastAPI app (app/api/main.py) using TestClient."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.api import main as main_module
from src.score import score_snapshots


@pytest.fixture
def client():
    return TestClient(main_module.app)


@pytest.fixture
def fake_bundle():
    pipeline = MagicMock()
    pipeline.predict_proba.return_value = np.array([[0.7, 0.3]])
    return {
        "pipeline": pipeline,
        "feature_cols": ["smart_5_raw", "smart_9_raw", "smart_194_raw", "smart_198_raw"],
        "active_model": "MODEL-X",
        "threshold": 0.5,
        "model_name": "xgb",
        "strategy": "class_weight",
    }


def test_health_works(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_score_with_too_few_snapshots_returns_422(client):
    payload = {
        "serial_number": "DRIVE1",
        "model": "MODEL-X",
        "snapshots": [{"date": f"2024-01-0{i}", "smart_5_raw": 0} for i in range(1, 6)],
    }
    response = client.post("/score", json=payload)
    assert response.status_code == 422


def test_unknown_drive_history_returns_404(client, monkeypatch):
    monkeypatch.setattr(main_module.service, "read_drive_history", lambda serial, days: None)
    response = client.get("/drives/UNKNOWN123/history")
    assert response.status_code == 404


def test_score_matches_batch_scoring_for_same_drive(client, monkeypatch, fake_bundle):
    monkeypatch.setattr(main_module.service, "bundle", fake_bundle)
    monkeypatch.setitem(main_module.service.cfg, "active_model", "MODEL-X")

    dates = pd.date_range("2024-01-01", periods=20, freq="D")
    snapshots = [
        {
            "date": d.strftime("%Y-%m-%d"),
            "smart_5_raw": 1.0,
            "smart_9_raw": 100.0,
            "smart_194_raw": 30.0,
            "smart_198_raw": 0.0,
        }
        for d in dates
    ]
    payload = {"serial_number": "DRIVE1", "model": "MODEL-X", "snapshots": snapshots}

    monkeypatch.setattr(main_module, "top_contributors", lambda pipeline, row, n=3: ["smart_5_raw"])

    response = client.post("/score", json=payload)
    assert response.status_code == 200
    api_score = response.json()["risk_score"]

    from src.features import build_feature_table

    snapshots_df = pd.DataFrame(
        [{**s, "serial_number": "DRIVE1", "model": "MODEL-X"} for s in snapshots]
    )
    snapshots_df["date"] = pd.to_datetime(snapshots_df["date"])
    feature_table = build_feature_table(snapshots_df)
    latest_row = feature_table.sort_values("date").tail(1)
    batch_result = score_snapshots(latest_row, fake_bundle)

    assert api_score == pytest.approx(float(batch_result["risk_score"].iloc[0]))
