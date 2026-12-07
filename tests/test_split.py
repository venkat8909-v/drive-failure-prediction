"""Tests for src/split.py: split ordering, purge gap and CV fold construction."""

from __future__ import annotations

import pandas as pd
import pytest

from src.split import check_splits, make_cv_folds


def _make_cfg(horizon_days: int = 30) -> dict:
    return {"horizon_days": horizon_days}


def _make_split_df(start: str, periods: int) -> pd.DataFrame:
    dates = pd.date_range(start, periods=periods, freq="D")
    return pd.DataFrame({"date": dates, "serial_number": ["A"] * periods, "label_30d": [0] * periods})


def test_check_splits_passes_on_valid_splits():
    splits = {
        "train": _make_split_df("2024-01-01", 60),
        "validation": _make_split_df("2024-04-01", 30),  # gap >= 30 days after train ends
        "test": _make_split_df("2024-06-01", 30),
    }
    check_splits(splits, _make_cfg(30))


def test_check_splits_fails_when_validation_row_moved_into_train():
    splits = {
        "train": _make_split_df("2024-01-01", 60),
        "validation": _make_split_df("2024-04-01", 30),
        "test": _make_split_df("2024-06-01", 30),
    }
    # Move a validation-period row into train, breaking strict time ordering.
    bad_row = pd.DataFrame({"date": [pd.Timestamp("2024-04-02")], "serial_number": ["A"], "label_30d": [0]})
    splits["train"] = pd.concat([splits["train"], bad_row], ignore_index=True)

    with pytest.raises(AssertionError):
        check_splits(splits, _make_cfg(30))


def test_cv_fold_validation_dates_later_than_training_by_horizon():
    dates = pd.date_range("2024-01-01", periods=200, freq="D")
    train_df = pd.DataFrame({"date": dates, "serial_number": ["A"] * 200, "label_30d": [0] * 200}).reset_index(drop=True)

    folds = make_cv_folds(train_df, n_folds=4, horizon_days=30)
    assert len(folds) == 4
    for train_idx, val_idx in folds:
        train_max_date = train_df.loc[train_idx, "date"].max()
        val_min_date = train_df.loc[val_idx, "date"].min()
        assert (val_min_date - train_max_date).days >= 30
