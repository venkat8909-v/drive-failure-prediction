"""Time-based train/validation/test splits with a purge gap (src/split.py)."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def assign_splits(df: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Split by quarter role, with a purge gap removing the last horizon_days of train/validation.

    The purge gap exists because the label of a row depends on failures up to horizon_days
    days in the future: a row within horizon_days of a split boundary could have its true
    label determined by data that belongs to the NEXT split, which would leak that split's
    information backwards. Removing those rows keeps every split's labels self-contained.

    A drive may legitimately appear in more than one split: in production the same drive is
    scored again on a later day, so a model must generalise to that case. We only log how many
    drives repeat across splits rather than forcing a drive into a single split.
    """
    horizon = pd.Timedelta(days=cfg["horizon_days"])
    role_to_quarter = {v["role"]: k for k, v in cfg["quarters"].items() if v["role"] in ("train", "validation", "test")}

    splits: dict[str, pd.DataFrame] = {}
    for role, quarter_key in role_to_quarter.items():
        quarter_df = df.loc[df["quarter"] == quarter_key].copy()
        if role in ("train", "validation"):
            cutoff = quarter_df["date"].max() - horizon
            quarter_df = quarter_df.loc[quarter_df["date"] <= cutoff]
        splits[role] = quarter_df

    # Log drives appearing in more than one split (expected and realistic, not an error).
    serials_by_split = {role: set(d["serial_number"]) for role, d in splits.items()}
    pairs = [("train", "validation"), ("validation", "test"), ("train", "test")]
    for a, b in pairs:
        overlap = serials_by_split[a] & serials_by_split[b]
        logger.info("Drives in both %s and %s: %d", a, b, len(overlap))

    for role, split_df in splits.items():
        logger.info(
            "Split %s: rows=%d drives=%d failures=%d positive_rate=%.4f%% first=%s last=%s",
            role,
            len(split_df),
            split_df["serial_number"].nunique(),
            int(split_df["label_30d"].sum()) if "label_30d" in split_df.columns else -1,
            100 * split_df["label_30d"].mean() if "label_30d" in split_df.columns and len(split_df) else 0.0,
            split_df["date"].min(),
            split_df["date"].max(),
        )

    return splits


def check_splits(splits: dict[str, pd.DataFrame], cfg: dict[str, Any]) -> None:
    """Raise AssertionError if splits are not strictly time-ordered with an adequate purge gap."""
    horizon = cfg["horizon_days"]
    order = ["train", "validation", "test"]
    for earlier, later in zip(order, order[1:]):
        if splits[earlier].empty or splits[later].empty:
            continue
        earlier_max = splits[earlier]["date"].max()
        later_min = splits[later]["date"].min()
        assert earlier_max < later_min, f"{earlier} dates are not strictly before {later} dates"
        gap_days = (later_min - earlier_max).days
        assert gap_days >= horizon, (
            f"Gap between {earlier} and {later} is {gap_days} days, needs >= {horizon}"
        )


def make_cv_folds(train_df: pd.DataFrame, n_folds: int = 4, horizon_days: int = 30) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window time folds on the train split, with a purge gap in each fold's training part.

    An early fold is skipped (not a crash) if its cumulative chunk span is shorter than the
    purge gap: the purge would remove every row, leaving nothing to train on. This happens
    when the train period is short relative to horizon_days, which is a property of the data,
    not a bug.
    """
    dates = np.sort(train_df["date"].unique())
    chunks = np.array_split(dates, n_folds + 1)

    folds = []
    for i in range(n_folds):
        train_dates = np.concatenate(chunks[: i + 1])
        val_dates = chunks[i + 1]

        purge_cutoff = train_dates.max() - np.timedelta64(horizon_days, "D")
        train_dates = train_dates[train_dates <= purge_cutoff]

        if len(train_dates) == 0 or len(val_dates) == 0:
            logger.warning("Skipping CV fold %d: purge gap leaves no training or validation rows", i)
            continue

        train_idx = train_df.index[train_df["date"].isin(train_dates)].to_numpy()
        val_idx = train_df.index[train_df["date"].isin(val_dates)].to_numpy()
        folds.append((train_idx, val_idx))

    return folds


def unseen_drive_subset(train_df: pd.DataFrame, eval_df: pd.DataFrame) -> pd.DataFrame:
    """Rows of eval_df whose drive never appears in train_df (a harder generalisation check)."""
    train_serials = set(train_df["serial_number"])
    return eval_df.loc[~eval_df["serial_number"].isin(train_serials)]


def random_split_wrong(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A DELIBERATELY WRONG random row-level split.

    This mixes days of the same drive across train and test (a drive's day 5 might be in
    train while its day 4 and day 6 are in test), which leaks information between the splits
    and inflates scores. It exists ONLY to demonstrate how misleading a naive split is;
    never use this for real model selection or evaluation.
    """
    shuffled = df.sample(frac=1.0, random_state=seed)
    n_test = int(len(shuffled) * test_size)
    test_df = shuffled.iloc[:n_test]
    train_df = shuffled.iloc[n_test:]
    return train_df, test_df


if __name__ == "__main__":
    from pathlib import Path

    from src.config import load_config

    cfg = load_config()
    features_path = Path(cfg["paths"]["processed"]) / "features.parquet"
    features_df = pd.read_parquet(features_path)

    splits = assign_splits(features_df, cfg)
    check_splits(splits, cfg)

    summary_rows = []
    for role, split_df in splits.items():
        summary_rows.append(
            {
                "split": role,
                "rows": len(split_df),
                "drives": split_df["serial_number"].nunique(),
                "failures": int(split_df["label_30d"].sum()),
                "positive_rate": split_df["label_30d"].mean() if len(split_df) else 0.0,
            }
        )
    print(pd.DataFrame(summary_rows).to_string(index=False))
