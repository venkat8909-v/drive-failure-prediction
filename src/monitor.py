"""Drift monitoring: PSI, weekly performance summary and rollout status (src/monitor.py)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

EPS = 1e-6
# "retrain" trigger: at least this many key features over the PSI threshold.
RETRAIN_FEATURE_COUNT = 3
# "retrain" trigger: weekly recall falling this much (relative) below the validation recall.
RECALL_DROP_RELATIVE = 0.30


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index between a reference and a current distribution."""
    reference = pd.Series(reference).dropna().to_numpy()
    current = pd.Series(current).dropna().to_numpy()
    if len(reference) == 0 or len(current) == 0:
        return 0.0

    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(reference, quantiles))
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf

    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)

    ref_pct = ref_counts / len(reference) + EPS
    cur_pct = cur_counts / len(current) + EPS

    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def feature_drift(reference_df: pd.DataFrame, current_df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """PSI per feature between reference (train) and current (drift quarter) data."""
    rows = []
    for col in feature_cols:
        if col not in reference_df.columns or col not in current_df.columns:
            continue
        value = psi(reference_df[col].to_numpy(), current_df[col].to_numpy())
        rows.append({"feature": col, "psi": value})
    result = pd.DataFrame(rows)
    return result


def weekly_summary(scored_df: pd.DataFrame) -> pd.DataFrame:
    """Weekly mean predicted probability and alert rate (plus precision/recall if labels exist)."""
    weekly = scored_df.set_index("date").resample("W").agg(
        mean_predicted_probability=("risk_score", "mean"),
        alert_rate=("flagged", "mean"),
    )
    if "label_30d" in scored_df.columns:

        def _weekly_precision(group: pd.DataFrame) -> float:
            tp = ((group["flagged"]) & (group["label_30d"] == 1)).sum()
            fp = ((group["flagged"]) & (group["label_30d"] == 0)).sum()
            return tp / (tp + fp) if (tp + fp) > 0 else 0.0

        def _weekly_recall(group: pd.DataFrame) -> float:
            tp = ((group["flagged"]) & (group["label_30d"] == 1)).sum()
            fn = ((~group["flagged"]) & (group["label_30d"] == 1)).sum()
            return tp / (tp + fn) if (tp + fn) > 0 else 0.0

        precision_series = scored_df.set_index("date").resample("W").apply(_weekly_precision)
        recall_series = scored_df.set_index("date").resample("W").apply(_weekly_recall)
        weekly["precision"] = precision_series
        weekly["recall"] = recall_series

    return weekly.reset_index()


def drift_status(drift_table: pd.DataFrame, weekly_df: pd.DataFrame, validation_recall: float | None = None) -> tuple[str, str]:
    """Return ("stable" | "warning" | "retrain", reason).

    Rules:
    - "retrain" if at least RETRAIN_FEATURE_COUNT features have PSI over the threshold flag,
      OR weekly recall drops by more than RECALL_DROP_RELATIVE relative to validation recall.
    - "warning" if any single feature exceeds the PSI threshold flag (but fewer than the
      retrain count) and no recall-drop trigger fired.
    - "stable" otherwise.
    """
    n_flagged = int(drift_table.get("flagged", pd.Series(dtype=bool)).sum()) if "flagged" in drift_table.columns else 0

    if n_flagged >= RETRAIN_FEATURE_COUNT:
        return "retrain", f"{n_flagged} features exceed the PSI threshold (>= {RETRAIN_FEATURE_COUNT})"

    if validation_recall and "recall" in weekly_df.columns and len(weekly_df):
        latest_recall = weekly_df["recall"].dropna().iloc[-1] if weekly_df["recall"].notna().any() else None
        if latest_recall is not None and latest_recall < validation_recall * (1 - RECALL_DROP_RELATIVE):
            return "retrain", (
                f"Weekly recall {latest_recall:.3f} is more than {RECALL_DROP_RELATIVE:.0%} below "
                f"validation recall {validation_recall:.3f}"
            )

    if n_flagged > 0:
        return "warning", f"{n_flagged} feature(s) exceed the PSI threshold"

    return "stable", "No feature drift or recall degradation detected"


if __name__ == "__main__":
    import json

    import joblib
    import matplotlib.pyplot as plt

    from src.config import load_config
    from src.features import get_feature_columns
    from src.score import score_snapshots

    cfg = load_config()
    processed_dir = Path(cfg["paths"]["processed"])
    df = pd.read_parquet(processed_dir / "features.parquet")
    df = df.loc[df["model"] == cfg["active_model"]]

    train_quarter = next(k for k, v in cfg["quarters"].items() if v["role"] == "train")
    drift_quarters = [k for k, v in cfg["quarters"].items() if v["role"] == "drift"]

    reference_df = df.loc[df["quarter"] == train_quarter]
    feature_cols = get_feature_columns(reference_df)

    reports_dir = Path(cfg["paths"]["reports"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    if not drift_quarters:
        print("No quarter with role 'drift' configured; skipping live drift comparison.")
        drift_table = pd.DataFrame(columns=["feature", "psi", "flagged"])
        weekly_df = pd.DataFrame()
        status, reason = "stable", "No drift quarter configured"
    else:
        current_df = df.loc[df["quarter"] == drift_quarters[0]]
        drift_table = feature_drift(reference_df, current_df, feature_cols)
        drift_table["flagged"] = drift_table["psi"] > cfg["psi_threshold"]
        drift_table.to_csv(reports_dir / "monitoring_report.csv", index=False)

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.bar(drift_table["feature"], drift_table["psi"])
        ax.axhline(cfg["psi_threshold"], color="red", linestyle="--", label="PSI threshold")
        ax.set_xlabel("Feature")
        ax.set_ylabel("PSI")
        ax.set_title("Population Stability Index by Feature")
        ax.tick_params(axis="x", rotation=90)
        ax.legend()
        fig.tight_layout()
        fig.savefig(figures_dir / "psi_by_feature.png")
        plt.close(fig)

        models_dir = Path(cfg["paths"]["models"])
        bundle = joblib.load(models_dir / "model_bundle.joblib")
        scored = score_snapshots(current_df, bundle)
        scored["label_30d"] = current_df["label_30d"].to_numpy()
        weekly_df = weekly_summary(scored)

        val_scores_path = reports_dir / "validation_scores.parquet"
        validation_recall = None
        if val_scores_path.exists():
            threshold_info = json.loads((reports_dir / "threshold.json").read_text())
            validation_recall = threshold_info["recall"]

        status, reason = drift_status(drift_table, weekly_df, validation_recall)

    with open(reports_dir / "rollout_plan.md", "w", encoding="utf-8") as f:
        f.write(
            "# Rollout Plan\n\n"
            "## Shadow mode\n"
            "Run the new model alongside the current one without acting on its output. "
            "Compare its daily ranked list and recall against the live model for 1-2 weeks.\n\n"
            "## Canary\n"
            "Apply the new model's recommendations to a small subset of datacenters or vaults. "
            "Monitor recall, precision and alert volume before expanding.\n\n"
            "## Full rollout\n"
            "Switch all datacenters to the new model once canary metrics match or beat shadow-mode "
            "expectations.\n\n"
            "## Rollback\n"
            "Keep the previous model and its frozen threshold available at all times. "
            "If recall drops or alerts spike unexpectedly, revert to the previous model immediately.\n"
        )

    with open(reports_dir / "drift_status.json", "w", encoding="utf-8") as f:
        json.dump({"status": status, "reason": reason}, f, indent=2)

    print(f"Drift status: {status} - {reason}")
