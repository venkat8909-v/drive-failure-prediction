"""Tests for src/monitor.py: PSI sanity checks and drift_status rule logic."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.monitor import drift_status, psi


def test_psi_near_zero_for_identical_distributions():
    rng = np.random.default_rng(0)
    data = rng.normal(size=5000)
    value = psi(data, data.copy())
    assert value < 0.01


def test_psi_large_for_shifted_distribution():
    rng = np.random.default_rng(0)
    reference = rng.normal(loc=0, scale=1, size=5000)
    current = rng.normal(loc=5, scale=1, size=5000)
    value = psi(reference, current)
    assert value > 0.2


def test_drift_status_stable_when_no_flags():
    drift_table = pd.DataFrame({"feature": ["a", "b"], "psi": [0.01, 0.02], "flagged": [False, False]})
    weekly_df = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=2, freq="W"), "recall": [0.8, 0.8]})
    status, _ = drift_status(drift_table, weekly_df, validation_recall=0.8)
    assert status == "stable"


def test_drift_status_warning_with_one_flag():
    drift_table = pd.DataFrame({"feature": ["a", "b"], "psi": [0.3, 0.02], "flagged": [True, False]})
    weekly_df = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=2, freq="W"), "recall": [0.8, 0.8]})
    status, _ = drift_status(drift_table, weekly_df, validation_recall=0.8)
    assert status == "warning"


def test_drift_status_retrain_with_three_flags():
    drift_table = pd.DataFrame(
        {"feature": ["a", "b", "c"], "psi": [0.3, 0.25, 0.4], "flagged": [True, True, True]}
    )
    weekly_df = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=2, freq="W"), "recall": [0.8, 0.8]})
    status, _ = drift_status(drift_table, weekly_df, validation_recall=0.8)
    assert status == "retrain"


def test_drift_status_retrain_on_recall_drop():
    drift_table = pd.DataFrame({"feature": ["a"], "psi": [0.01], "flagged": [False]})
    weekly_df = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=2, freq="W"), "recall": [0.8, 0.4]})
    status, reason = drift_status(drift_table, weekly_df, validation_recall=0.8)
    assert status == "retrain"
    assert "recall" in reason.lower()
