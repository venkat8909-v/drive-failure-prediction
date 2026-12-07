"""Tests for src/features.py: the most important leakage guard in the project."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features import (
    TrainOnlyCleaner,
    build_feature_table,
    get_feature_columns,
)


def _synthetic_drive_history(n_days: int = 40) -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "serial_number": ["DRIVE1"] * n_days,
            "date": dates,
            "model": ["MODEL-X"] * n_days,
            "capacity_bytes": [1_000_000_000_000] * n_days,
            "failure": [0] * n_days,
            "quarter": ["q1"] * n_days,
            "datacenter": ["dc1"] * n_days,
            "cluster_id": ["01"] * n_days,
            "vault_id": ["100"] * n_days,
            "pod_id": ["1"] * n_days,
            "pod_slot_num": ["1"] * n_days,
            "is_legacy_format": ["false"] * n_days,
            "smart_5_raw": rng.integers(0, 5, n_days).astype(float),
            "smart_9_raw": np.arange(n_days, dtype=float) * 24,
            "smart_187_raw": rng.integers(0, 3, n_days).astype(float),
            "smart_188_raw": rng.integers(0, 3, n_days).astype(float),
            "smart_194_raw": rng.integers(20, 40, n_days).astype(float),
            "smart_197_raw": rng.integers(0, 2, n_days).astype(float),
            "smart_198_raw": rng.integers(0, 2, n_days).astype(float),
        }
    )
    return df


def test_no_future_leakage():
    """Features computed for day D must not change when future rows are removed."""
    df = _synthetic_drive_history(n_days=40)
    full_features = build_feature_table(df)

    cutoff_day = 25
    cutoff_date = df["date"].iloc[cutoff_day]
    truncated = df.loc[df["date"] <= cutoff_date].copy()
    truncated_features = build_feature_table(truncated)

    full_row = full_features.loc[full_features["date"] == cutoff_date].reset_index(drop=True)
    truncated_row = truncated_features.loc[truncated_features["date"] == cutoff_date].reset_index(drop=True)

    common_cols = [c for c in full_row.columns if c in truncated_row.columns]
    pd.testing.assert_frame_equal(
        full_row[common_cols].sort_index(axis=1),
        truncated_row[common_cols].sort_index(axis=1),
        check_dtype=False,
    )


def test_cleaner_learns_only_from_train():
    """Dropped columns, clip limits and log-cols come from TRAIN only and don't shift on val data."""
    rng = np.random.default_rng(0)
    train_df = pd.DataFrame(
        {
            "a": rng.exponential(scale=2.0, size=500),
            "b": np.zeros(500),  # constant -> dropped
        }
    )
    cleaner = TrainOnlyCleaner(skew_threshold=1.0)
    cleaner.fit(train_df)

    rules_before = cleaner.to_dict()

    # A validation set with a very different distribution must not change the learned rules.
    val_df = pd.DataFrame(
        {
            "a": rng.exponential(scale=50.0, size=200),
            "b": np.ones(200),
        }
    )
    cleaner.transform(val_df)
    rules_after = cleaner.to_dict()

    assert rules_before == rules_after
    assert "b" in cleaner.constant_cols_


def test_imputer_statistics_from_train_only():
    """The imputer's median statistics must reflect train data only, not train+validation."""
    from sklearn.impute import SimpleImputer

    train = pd.DataFrame({"x": [1.0, 2.0, 3.0, np.nan]})
    val = pd.DataFrame({"x": [100.0, 200.0, np.nan]})

    imputer = SimpleImputer(strategy="median")
    imputer.fit(train[["x"]])

    assert imputer.statistics_[0] == 2.0  # median of [1, 2, 3]

    combined_median = pd.concat([train["x"], val["x"]]).median()
    assert imputer.statistics_[0] != combined_median


def test_get_feature_columns_excludes_identity_and_optionally_location():
    df = build_feature_table(_synthetic_drive_history(n_days=20))
    with_location = get_feature_columns(df, use_location=True)
    without_location = get_feature_columns(df, use_location=False)

    for excluded in ["serial_number", "date", "model", "failure", "quarter", "capacity_bytes"]:
        assert excluded not in with_location

    assert "vault_id" in with_location
    assert "vault_id" not in without_location
