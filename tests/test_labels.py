"""Unit tests for src/labels.py add_label, using small hand-built DataFrames."""

from __future__ import annotations

import pandas as pd

from src.labels import add_label


def _make_df(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df


def test_drive_failing_on_day_10():
    # Drive fails on day 10 (2024-01-10). Days 1-9 are within the 30-day horizon -> label 1.
    # The failure row itself (day 10) must be dropped entirely.
    rows = [
        {"serial_number": "A", "date": f"2024-01-{day:02d}", "failure": 1 if day == 10 else 0}
        for day in range(1, 11)
    ]
    df = _make_df(rows)
    out, summary = add_label(df, horizon_days=30)

    assert (out["date"] == pd.Timestamp("2024-01-10")).sum() == 0
    assert out["label_30d"].eq(1).all()
    assert len(out) == 9
    assert summary["rows_dropped_failure_day_and_after"] == 1


def test_failure_exactly_31_days_later_gets_label_0():
    # Row on day 1, failure 31 days later -> outside the horizon -> label 0.
    rows = [
        {"serial_number": "B", "date": "2024-01-01", "failure": 0},
        {"serial_number": "B", "date": "2024-01-31", "failure": 0},
        {"serial_number": "B", "date": "2024-02-01", "failure": 1},
    ]
    df = _make_df(rows)
    out, _ = add_label(df, horizon_days=30)

    day1_label = out.loc[out["date"] == pd.Timestamp("2024-01-01"), "label_30d"].iloc[0]
    assert day1_label == 0


def test_healthy_drive_all_zero_and_last_30_days_dropped():
    # A drive that never fails: every remaining row is label 0, and the last
    # horizon_days days of the data window are dropped (unlabelable).
    dates = pd.date_range("2024-01-01", periods=60, freq="D")
    rows = [{"serial_number": "C", "date": d, "failure": 0} for d in dates]
    df = _make_df(rows)
    out, summary = add_label(df, horizon_days=30)

    assert out["label_30d"].eq(0).all()
    assert len(out) == 30
    assert summary["rows_dropped_unlabelable"] == 30


def test_positive_rate_matches_data():
    rows = [
        {"serial_number": "A", "date": f"2024-01-{day:02d}", "failure": 1 if day == 10 else 0}
        for day in range(1, 11)
    ]
    dates = pd.date_range("2024-01-01", periods=60, freq="D")
    rows += [{"serial_number": "C", "date": d, "failure": 0} for d in dates]
    df = _make_df(rows)
    out, summary = add_label(df, horizon_days=30)

    assert summary["positives"] == int(out["label_30d"].sum())
    assert summary["positive_rate"] == out["label_30d"].mean()
