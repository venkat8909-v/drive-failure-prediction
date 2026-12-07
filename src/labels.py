"""Build the 30-day failure label (src/labels.py).

This is the most error-prone step in the project: getting the label wrong silently
breaks every downstream metric, so the logic here is small, vectorised and unit-tested.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def add_label(df: pd.DataFrame, horizon_days: int = 30) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Add label_30d to a concatenation of ALL quarters, sorted by serial_number and date.

    label_30d = 1 iff the drive has a recorded failure and the row's date is strictly
    before the failure date and within `horizon_days` days of it.
    """
    df = df.sort_values(["serial_number", "date"]).reset_index(drop=True)
    rows_in = len(df)

    # One failure_date per drive (failure = 1 marks only the drive's last day).
    failure_dates = (
        df.loc[df["failure"] == 1, ["serial_number", "date"]]
        .rename(columns={"date": "failure_date"})
        .drop_duplicates(subset=["serial_number"], keep="first")
    )
    df = df.merge(failure_dates, on="serial_number", how="left")

    # The failure day and anything after it cannot be used: the drive is already gone,
    # and including it would let the model trivially see the outcome it is meant to predict.
    on_or_after_failure = df["failure_date"].notna() & (df["date"] >= df["failure_date"])
    rows_dropped_failure_day_and_after = int(on_or_after_failure.sum())
    df = df.loc[~on_or_after_failure].copy()

    days_to_failure = (df["failure_date"] - df["date"]).dt.days
    df["label_30d"] = (
        df["failure_date"].notna() & (days_to_failure > 0) & (days_to_failure <= horizon_days)
    ).astype(int)

    # Rows in the final horizon_days days of the data window are dropped for drives that
    # never fail in this data: we cannot know whether they fail just after the data ends,
    # so labelling them 0 would silently teach the model a wrong negative.
    max_date = df["date"].max()
    cutoff = max_date - pd.Timedelta(days=horizon_days)
    unlabelable = df["failure_date"].isna() & (df["date"] > cutoff)
    rows_dropped_unlabelable = int(unlabelable.sum())
    df = df.loc[~unlabelable].copy()

    df = df.drop(columns=["failure_date"])

    positives = int(df["label_30d"].sum())
    positive_rate = positives / len(df) if len(df) else 0.0

    summary = {
        "rows_in": rows_in,
        "rows_dropped_failure_day_and_after": rows_dropped_failure_day_and_after,
        "rows_dropped_unlabelable": rows_dropped_unlabelable,
        "positives": positives,
        "positive_rate": positive_rate,
    }
    logger.info("Labelling summary: %s", summary)
    return df, summary


if __name__ == "__main__":
    from src.config import load_config

    cfg = load_config()
    processed_dir = Path(cfg["paths"]["processed"])
    quarter_files = sorted(processed_dir.glob("*.parquet"))
    quarter_files = [f for f in quarter_files if f.stem != "labelled" and f.stem != "features"]

    all_quarters = pd.concat([pd.read_parquet(f) for f in quarter_files], ignore_index=True)
    labelled_df, summary = add_label(all_quarters, horizon_days=cfg["horizon_days"])

    out_path = processed_dir / "labelled.parquet"
    labelled_df.to_parquet(out_path, index=False)

    print(summary)
    print("Labelling complete")
