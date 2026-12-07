"""Tests for src/score.py build_daily_list, on a small synthetic snapshot."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest


def _synthetic_snapshots(n_drives: int = 5, n_days: int = 20) -> pd.DataFrame:
    rows = []
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    rng = np.random.default_rng(1)
    for i in range(n_drives):
        for d in dates:
            rows.append(
                {
                    "date": d,
                    "serial_number": f"DRIVE{i}",
                    "model": "MODEL-X",
                    "capacity_bytes": 1_000_000_000_000,
                    "vault_id": "100",
                    "pod_id": "1",
                    "pod_slot_num": "1",
                    "datacenter": "dc1",
                    "cluster_id": "01",
                    "is_legacy_format": "false",
                    "smart_5_raw": float(rng.integers(0, 5)),
                    "smart_9_raw": float(i * 24),
                    "smart_194_raw": float(rng.integers(20, 40)),
                    "smart_198_raw": float(rng.integers(0, 2)),
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def fake_bundle():
    pipeline = MagicMock()
    pipeline.predict_proba.return_value = np.column_stack(
        [np.linspace(0.9, 0.1, 5), np.linspace(0.1, 0.9, 5)]
    )
    return {
        "pipeline": pipeline,
        "feature_cols": ["smart_5_raw", "smart_9_raw", "smart_194_raw", "smart_198_raw"],
        "active_model": "MODEL-X",
        "threshold": 0.5,
    }


def test_build_daily_list_output(fake_bundle):
    from src.score import build_daily_list

    cfg = {"active_model": "MODEL-X", "alert_budget_k": 3}
    snapshots = _synthetic_snapshots(n_drives=5, n_days=20)

    with patch("src.score.load_bundle", return_value=fake_bundle), patch(
        "src.score.top_contributors", return_value=["smart_5_raw", "smart_9_raw", "smart_194_raw"]
    ):
        result = build_daily_list(snapshots, cfg)

    assert len(result) == 3  # top_k = 3
    assert list(result["risk_score"]) == sorted(result["risk_score"], reverse=True)
    for col in ["serial_number", "date", "model", "risk_score", "flagged", "top_contributors"]:
        assert col in result.columns
