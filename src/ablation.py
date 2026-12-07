"""Location-feature ablation study (src/ablation.py)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import mlflow
import pandas as pd
from sklearn.inspection import permutation_importance

from src.evaluate import compute_metrics, recall_at_top_k_per_day
from src.features import get_feature_columns
from src.split import assign_splits, unseen_drive_subset
from src.train import build_pipeline

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

PR_AUC_MEANINGFUL_DIFF = 0.01


def run_ablation(cfg: dict[str, Any]) -> pd.DataFrame:
    """Compare validation performance with/without location features, including unseen-drive checks."""
    models_dir = Path(cfg["paths"]["models"])
    bundle = joblib.load(models_dir / "model_bundle.joblib")
    model_name, strategy, params = bundle["model_name"], bundle["strategy"], bundle["params"]
    threshold = bundle["threshold"] if bundle["threshold"] is not None else 0.5

    processed_dir = Path(cfg["paths"]["processed"])
    df = pd.read_parquet(processed_dir / "features.parquet")
    df = df.loc[df["model"] == cfg["active_model"]]
    splits = assign_splits(df, cfg)
    train_df, val_df = splits["train"], splits["validation"]

    def _evaluate(feature_cols: list[str], eval_df: pd.DataFrame, label: str):
        pipeline = build_pipeline(model_name, strategy, feature_cols, params=params, cfg=cfg)
        pipeline.fit(train_df[feature_cols], train_df["label_30d"])
        if len(eval_df) == 0:
            return {
                "experiment": label,
                "n_rows": 0,
                "pr_auc": float("nan"),
                "recall_at_top_k": float("nan"),
                "precision_at_threshold": float("nan"),
                "recall_at_threshold": float("nan"),
            }, pipeline

        score = pipeline.predict_proba(eval_df[feature_cols])[:, 1]
        metrics = compute_metrics(eval_df["label_30d"].to_numpy(), score, threshold)
        recall_top_k = recall_at_top_k_per_day(
            eval_df.assign(_score=score), "_score", "label_30d", cfg["alert_budget_k"]
        )
        return {
            "experiment": label,
            "n_rows": len(eval_df),
            "pr_auc": metrics["pr_auc"],
            "recall_at_top_k": recall_top_k,
            "precision_at_threshold": metrics["precision"],
            "recall_at_threshold": metrics["recall"],
        }, pipeline

    results = []

    feats_a = get_feature_columns(train_df, use_location=True)
    res_a, pipeline_a = _evaluate(feats_a, val_df, "A_with_location")
    results.append(res_a)

    feats_b = get_feature_columns(train_df, use_location=False)
    res_b, _ = _evaluate(feats_b, val_df, "B_without_location")
    results.append(res_b)

    feats_c = [c for c in feats_b if c != "is_legacy_format"]
    res_c, _ = _evaluate(feats_c, val_df, "C_without_location_and_legacy")
    results.append(res_c)

    unseen_val = unseen_drive_subset(train_df, val_df)
    res_d1, _ = _evaluate(feats_a, unseen_val, "D_A_unseen_drives")
    results.append(res_d1)
    res_d2, _ = _evaluate(feats_b, unseen_val, "D_B_unseen_drives")
    results.append(res_d2)

    if "vault_id" in val_df.columns:
        train_vaults = set(train_df["vault_id"].dropna())
        unseen_vault_val = val_df.loc[~val_df["vault_id"].isin(train_vaults)]
        res_d3, _ = _evaluate(feats_a, unseen_vault_val, "D_A_unseen_vaults")
        results.append(res_d3)

    results_df = pd.DataFrame(results)

    perm = permutation_importance(
        pipeline_a,
        val_df[feats_a],
        val_df["label_30d"],
        n_repeats=5,
        random_state=cfg["seed"],
        scoring="average_precision",
    )
    importance_df = (
        pd.DataFrame(
            {"feature": feats_a, "importance_mean": perm.importances_mean, "importance_std": perm.importances_std}
        )
        .sort_values("importance_mean", ascending=False)
        .head(15)
    )

    reports_dir = Path(cfg["paths"]["reports"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(reports_dir / "ablation_results.csv", index=False)
    importance_df.to_csv(reports_dir / "ablation_importance.csv", index=False)

    mlflow.set_experiment("drive-failure-ablation")
    with mlflow.start_run(run_name="location_ablation"):
        for _, row in results_df.iterrows():
            if pd.notna(row["pr_auc"]):
                mlflow.log_metric(f"{row['experiment']}_pr_auc", row["pr_auc"])

    pr_a = results_df.loc[results_df["experiment"] == "A_with_location", "pr_auc"].iloc[0]
    pr_b = results_df.loc[results_df["experiment"] == "B_without_location", "pr_auc"].iloc[0]
    if pr_a > pr_b + PR_AUC_MEANINGFUL_DIFF:
        conclusion = "Location features HELP: validation PR-AUC drops meaningfully without them."
    elif pr_b > pr_a + PR_AUC_MEANINGFUL_DIFF:
        conclusion = "Location features HURT or act as a PROXY: validation PR-AUC improves without them."
    else:
        conclusion = "Location features make little difference either way on validation PR-AUC."
    print(conclusion)

    return results_df


if __name__ == "__main__":
    from src.config import load_config

    cfg = load_config()
    run_ablation(cfg)
    print("Ablation complete. See reports/ablation_results.csv and reports/ablation_importance.csv")
