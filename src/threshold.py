"""Cost-based threshold selection and a one-time final test evaluation (src/threshold.py)."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.evaluate import (
    alerts_per_day,
    compute_metrics,
    confusion_values,
    plot_confusion_matrix,
    plot_pr,
    plot_roc,
    plot_threshold_curves,
    recall_at_top_k_per_day,
)
from src.split import assign_splits, random_split_wrong
from src.train import build_pipeline

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def choose_threshold(y_true: np.ndarray, y_score: np.ndarray, dates: pd.Series, cfg: dict[str, Any]) -> dict[str, Any]:
    """Sweep thresholds and pick the lowest-cost one that respects the daily alert budget.

    Accuracy plays no role here: with failures far below 1% of rows, almost every threshold
    scores near-perfect accuracy, so accuracy cannot distinguish a good threshold from a bad one.
    The cost model (missed failure vs. false alarm) and the alert budget are what matter.
    """
    thresholds = np.linspace(0.0, 1.0, 200)
    score_df = pd.DataFrame({"date": dates.to_numpy(), "_score": y_score})

    sweep_rows = []
    for t in thresholds:
        cm = confusion_values(y_true, y_score, t)
        tp, fp, fn = cm["TP"], cm["FP"], cm["FN"]
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        total_cost = fn * cfg["cost_missed_failure"] + fp * cfg["cost_false_alarm"]
        daily_alerts = alerts_per_day(score_df, "_score", t)
        sweep_rows.append(
            {
                "threshold": t,
                "precision": precision,
                "recall": recall,
                "total_cost": total_cost,
                "alerts_per_day": daily_alerts,
                **cm,
            }
        )
    sweep_df = pd.DataFrame(sweep_rows)

    within_budget = sweep_df.loc[sweep_df["alerts_per_day"] <= cfg["alert_budget_k"]]
    candidates = within_budget if len(within_budget) else sweep_df
    best_row = candidates.loc[candidates["total_cost"].idxmin()]

    return {
        "threshold": float(best_row["threshold"]),
        "total_cost": float(best_row["total_cost"]),
        "precision": float(best_row["precision"]),
        "recall": float(best_row["recall"]),
        "alerts_per_day": float(best_row["alerts_per_day"]),
        "sweep": sweep_df,
    }


def freeze_threshold(cfg: dict[str, Any]) -> None:
    """Score VALIDATION with the tuned model, pick and freeze the threshold."""
    models_dir = Path(cfg["paths"]["models"])
    bundle = joblib.load(models_dir / "model_bundle.joblib")

    processed_dir = Path(cfg["paths"]["processed"])
    df = pd.read_parquet(processed_dir / "features.parquet")
    df = df.loc[df["model"] == cfg["active_model"]]
    splits = assign_splits(df, cfg)
    val_df = splits["validation"]

    val_score = bundle["pipeline"].predict_proba(val_df[bundle["feature_cols"]])[:, 1]
    y_val = val_df["label_30d"].to_numpy()

    result = choose_threshold(y_val, val_score, val_df["date"], cfg)
    sweep_df = result.pop("sweep")

    reports_dir = Path(cfg["paths"]["reports"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    with open(reports_dir / "threshold.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    bundle["threshold"] = result["threshold"]
    joblib.dump(bundle, models_dir / "model_bundle.joblib")

    scores_out = val_df[["serial_number", "date", "label_30d"]].copy()
    scores_out["score"] = val_score
    scores_out.to_parquet(reports_dir / "validation_scores.parquet", index=False)

    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_threshold_curves(y_val, val_score, str(figures_dir / "threshold_precision_recall_f1.png"))

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(sweep_df["threshold"], sweep_df["total_cost"])
    ax.axvline(result["threshold"], color="red", linestyle="--", label=f"Chosen threshold={result['threshold']:.3f}")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Total expected cost")
    ax.set_title("Cost vs Threshold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "cost_vs_threshold.png")
    plt.close(fig)

    logger.info("Frozen threshold: %.4f (cost=%.0f)", result["threshold"], result["total_cost"])


def final_test(cfg: dict[str, Any], force: bool = False) -> dict[str, Any]:
    """Score TEST exactly once with the frozen threshold. Raises if already run (unless force)."""
    reports_dir = Path(cfg["paths"]["reports"])
    results_path = reports_dir / "test_results.json"
    if results_path.exists() and not force:
        raise RuntimeError(
            "The test set was already evaluated. Use --force only if you accept the risk of "
            "overfitting to the test set."
        )

    models_dir = Path(cfg["paths"]["models"])
    bundle = joblib.load(models_dir / "model_bundle.joblib")
    if bundle["threshold"] is None:
        raise RuntimeError("No frozen threshold found. Run `--step freeze` first.")

    processed_dir = Path(cfg["paths"]["processed"])
    df = pd.read_parquet(processed_dir / "features.parquet")
    df = df.loc[df["model"] == cfg["active_model"]]
    splits = assign_splits(df, cfg)
    val_df, test_df = splits["validation"], splits["test"]

    test_score = bundle["pipeline"].predict_proba(test_df[bundle["feature_cols"]])[:, 1]
    y_test = test_df["label_30d"].to_numpy()
    threshold = bundle["threshold"]

    test_metrics = compute_metrics(y_test, test_score, threshold)
    cm = confusion_values(y_test, test_score, threshold)
    total_cost = cm["FN"] * cfg["cost_missed_failure"] + cm["FP"] * cfg["cost_false_alarm"]
    recall_top_k = recall_at_top_k_per_day(
        test_df.assign(_score=test_score), "_score", "label_30d", cfg["alert_budget_k"]
    )

    val_score = bundle["pipeline"].predict_proba(val_df[bundle["feature_cols"]])[:, 1]
    val_pr_auc = compute_metrics(val_df["label_30d"].to_numpy(), val_score, threshold)["pr_auc"]
    gap = val_pr_auc - test_metrics["pr_auc"]

    # Demonstrate leakage inflation: fit the same configuration on a deliberately wrong
    # random row-level split, which mixes a drive's days across train and test.
    train_df_full = pd.concat([splits["train"], val_df, test_df], ignore_index=True)
    wrong_train, wrong_test = random_split_wrong(train_df_full, test_size=0.2, seed=cfg["seed"])
    wrong_pipeline = build_pipeline(bundle["model_name"], bundle["strategy"], bundle["feature_cols"], params=bundle["params"], cfg=cfg)
    wrong_pipeline.fit(wrong_train[bundle["feature_cols"]], wrong_train["label_30d"])
    wrong_score = wrong_pipeline.predict_proba(wrong_test[bundle["feature_cols"]])[:, 1]
    wrong_pr_auc = compute_metrics(wrong_test["label_30d"].to_numpy(), wrong_score, threshold)["pr_auc"]

    results = {
        "threshold": threshold,
        "test_metrics": test_metrics,
        "total_cost": total_cost,
        "recall_at_top_k": recall_top_k,
        "validation_pr_auc": val_pr_auc,
        "test_pr_auc": test_metrics["pr_auc"],
        "validation_vs_test_pr_auc_gap": gap,
        "wrong_random_split_pr_auc": wrong_pr_auc,
        "leakage_inflation": wrong_pr_auc - test_metrics["pr_auc"],
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(y_test, test_score, threshold, str(figures_dir / "test_confusion_matrix.png"))
    plot_roc(y_test, test_score, str(figures_dir / "test_roc.png"))
    plot_pr(y_test, test_score, str(figures_dir / "test_pr.png"))

    logger.info("Test results: %s", results)
    return results


if __name__ == "__main__":
    from src.config import load_config

    parser = argparse.ArgumentParser()
    parser.add_argument("--step", choices=["freeze", "test"], required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    if args.step == "freeze":
        freeze_threshold(cfg)
    else:
        result = final_test(cfg, force=args.force)
        print(json.dumps(result, indent=2))
