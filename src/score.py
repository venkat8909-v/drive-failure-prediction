"""Reusable batch scoring logic (src/score.py). The ONLY place scoring logic exists.

Both the nightly batch job (this file's main block) and the FastAPI /score endpoint
import these functions, so training-serving skew is structurally avoided.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.features import build_feature_table

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

REQUIRED_SNAPSHOT_COLUMNS = {"date", "serial_number", "model"}
MIN_HISTORY_DAYS = 15


def load_bundle(cfg: dict[str, Any]) -> dict[str, Any]:
    """Load models/model_bundle.joblib; raise a clear error if no threshold has been frozen yet."""
    models_dir = Path(cfg["paths"]["models"])
    bundle_path = models_dir / "model_bundle.joblib"
    if not bundle_path.exists():
        raise FileNotFoundError(f"No model bundle found at {bundle_path}. Run src/tune.py first.")

    bundle = joblib.load(bundle_path)
    if bundle.get("threshold") is None:
        raise ValueError("Run the threshold step first (src/threshold.py --step freeze).")
    return bundle


def score_snapshots(feature_df: pd.DataFrame, bundle: dict[str, Any]) -> pd.DataFrame:
    """Score each row of feature_df with the bundle's pipeline and frozen threshold."""
    feature_cols = bundle["feature_cols"]
    missing = [c for c in feature_cols if c not in feature_df.columns]
    if missing:
        raise ValueError(f"score_snapshots: feature_df is missing required columns: {missing}")

    risk_score = bundle["pipeline"].predict_proba(feature_df[feature_cols])[:, 1]
    threshold = bundle["threshold"]

    return pd.DataFrame(
        {
            "serial_number": feature_df["serial_number"].to_numpy(),
            "date": feature_df["date"].to_numpy(),
            "model": feature_df["model"].to_numpy(),
            "risk_score": risk_score,
            "flagged": risk_score >= threshold,
        }
    )


def top_contributors(pipeline, feature_df_row: pd.DataFrame, n: int = 3) -> list[str]:
    """Return the n features contributing most to the score for a single row.

    The pipeline's preprocessing steps (select, cleaner, imputer, [scaler]) are applied in
    order, skipping any resampler (SMOTE/undersampling only implement fit_resample, and
    imblearn's own Pipeline already skips them at inference time the same way).
    """
    model = pipeline.named_steps["model"]
    x_transformed = feature_df_row
    cleaner = None
    for name, step in pipeline.steps:
        if name == "model":
            break
        if hasattr(step, "transform"):
            x_transformed = step.transform(x_transformed)
            if name == "cleaner":
                cleaner = step
    x_transformed = np.asarray(x_transformed)

    base_names = [str(c) for c in cleaner.get_feature_names_out()]
    n_indicators = x_transformed.shape[1] - len(base_names)
    feature_names = base_names + [f"missing_indicator_{i}" for i in range(max(n_indicators, 0))]

    model_type = type(model).__name__
    if model_type in ("RandomForestClassifier", "XGBClassifier"):
        import shap

        explainer = shap.TreeExplainer(model)
        raw_shap = explainer.shap_values(x_transformed)
        if isinstance(raw_shap, list):
            # Older SHAP API: one array per class.
            values = np.asarray(raw_shap[1])[0]
        else:
            arr = np.asarray(raw_shap)
            # Newer SHAP API can return (n_samples, n_features, n_classes) for binary
            # classifiers; take the positive class. Otherwise it's (n_samples, n_features).
            values = arr[0, :, 1] if arr.ndim == 3 else arr[0]
        contributions = np.abs(values)
    else:
        coefs = model.coef_.ravel()
        contributions = np.abs(coefs * x_transformed[0])

    top_idx = np.argsort(contributions)[::-1][:n]
    return [feature_names[i] for i in top_idx if i < len(feature_names)]


def build_daily_list(snapshots_df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Build the ranked daily replacement list from recent per-drive snapshots."""
    missing = REQUIRED_SNAPSHOT_COLUMNS - set(snapshots_df.columns)
    if missing:
        raise ValueError(f"build_daily_list: snapshots_df is missing required columns: {missing}")

    bad_models = set(snapshots_df["model"].unique()) - {cfg["active_model"]}
    if bad_models:
        raise ValueError(f"build_daily_list: snapshots contain unexpected drive models: {bad_models}")

    bundle = load_bundle(cfg)

    history_days = snapshots_df.groupby("serial_number")["date"].nunique()
    too_short = history_days[history_days < MIN_HISTORY_DAYS]
    if len(too_short):
        logger.warning("Dropping %d drives with fewer than %d days of history", len(too_short), MIN_HISTORY_DAYS)
        snapshots_df = snapshots_df.loc[~snapshots_df["serial_number"].isin(too_short.index)]

    feature_table = build_feature_table(snapshots_df)
    latest_idx = feature_table.groupby("serial_number")["date"].idxmax()
    latest_rows = feature_table.loc[latest_idx].reset_index(drop=True)

    scored = score_snapshots(latest_rows, bundle)
    scored = scored.sort_values("risk_score", ascending=False).head(cfg["alert_budget_k"]).reset_index(drop=True)

    extra_cols = [c for c in ["vault_id", "pod_id", "pod_slot_num"] if c in latest_rows.columns]
    merged = scored.merge(
        latest_rows[["serial_number"] + extra_cols], on="serial_number", how="left"
    )

    contributors = []
    for serial in merged["serial_number"]:
        row = latest_rows.loc[latest_rows["serial_number"] == serial, bundle["feature_cols"]]
        contributors.append(top_contributors(bundle["pipeline"], row, n=3))
    merged["top_contributors"] = contributors

    return merged


if __name__ == "__main__":
    from src.config import load_config

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Folder or Parquet file of recent snapshots")
    parser.add_argument("--date", required=False, help="Scoring date label used in the output filename")
    args = parser.parse_args()

    cfg = load_config()
    start = time.time()

    input_path = Path(args.input)
    if input_path.is_dir():
        files = sorted(input_path.glob("*.parquet")) or sorted(input_path.glob("*.csv"))
        snapshots = pd.concat(
            [pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f) for f in files], ignore_index=True
        )
    else:
        snapshots = pd.read_parquet(input_path) if input_path.suffix == ".parquet" else pd.read_csv(input_path)

    daily_list = build_daily_list(snapshots, cfg)

    date_label = args.date or str(pd.Timestamp.today().date())
    reports_dir = Path(cfg["paths"]["reports"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_path = reports_dir / f"daily_replacement_list_{date_label}.csv"
    daily_list.to_csv(out_path, index=False)

    runtime = time.time() - start
    print(
        f"Scored {daily_list['serial_number'].nunique()} drives, "
        f"{int(daily_list['flagged'].sum())} flagged, runtime {runtime:.2f}s"
    )
    print("Scoring complete")
