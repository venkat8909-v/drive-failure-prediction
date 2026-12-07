"""Metrics, plots and baselines (src/evaluate.py), written before any model is trained.

Accuracy is never used as the primary metric here: failures are far below 1% of rows,
so a model that always predicts "no failure" scores above 99% accuracy while catching
nothing. Recall (with PR-AUC as co-primary and precision as a guardrail) is what matters.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

FIGURES_DIR = Path("reports/figures")


def confusion_values(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> dict[str, int]:
    """TN, FP, FN, TP at a given score threshold."""
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(y_score) >= threshold).astype(int)
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    return {"TN": tn, "FP": fp, "FN": fn, "TP": tp}


def compute_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> dict[str, float]:
    """Accuracy, precision, recall, F1, ROC-AUC, PR-AUC and the confusion counts.

    Accuracy is included only so it can be shown to be misleading on this data (the
    "accuracy trap"); it must never be used to pick a model or a threshold.
    """
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(y_score) >= threshold).astype(int)
    cm = confusion_values(y_true, y_score, threshold)
    tp, fp, fn = cm["TP"], cm["FP"], cm["FN"]

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    try:
        roc_auc = roc_auc_score(y_true, y_score) if len(np.unique(y_true)) > 1 else 0.0
    except ValueError:
        roc_auc = 0.0
    try:
        pr_auc = average_precision_score(y_true, y_score) if len(np.unique(y_true)) > 1 else 0.0
    except ValueError:
        pr_auc = 0.0

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        **cm,
    }


def recall_at_top_k_per_day(df: pd.DataFrame, score_col: str, label_col: str, k: int) -> float:
    """Fraction of ALL positive rows that fall inside each day's top-k highest-scoring rows."""
    total_positives = df[label_col].sum()
    if total_positives == 0:
        return 0.0

    def _top_k(group: pd.DataFrame) -> pd.DataFrame:
        return group.nlargest(k, score_col)

    top_k_df = df.groupby("date", group_keys=False).apply(_top_k, include_groups=False)
    caught = top_k_df[label_col].sum()
    return float(caught / total_positives)


def alerts_per_day(df: pd.DataFrame, score_col: str, threshold: float) -> float:
    """Average number of rows scoring above threshold, per date."""
    flagged = df.assign(_flag=(df[score_col] >= threshold).astype(int))
    per_day = flagged.groupby("date")["_flag"].sum()
    return float(per_day.mean()) if len(per_day) else 0.0


def plot_confusion_matrix(y_true: np.ndarray, y_score: np.ndarray, threshold: float, path: str) -> None:
    cm = confusion_values(y_true, y_score, threshold)
    matrix = np.array([[cm["TN"], cm["FP"]], [cm["FN"], cm["TP"]]])

    fig, ax = plt.subplots(figsize=(5, 5))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred 0", "Pred 1"])
    ax.set_yticklabels(["True 0", "True 1"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=14)
    ax.set_title("Confusion Matrix")
    fig.colorbar(im, ax=ax, label="Count")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def plot_roc(y_true: np.ndarray, y_score: np.ndarray, path: str) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc = roc_auc_score(y_true, y_score)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(fpr, tpr, label=f"ROC (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend()
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def plot_pr(y_true: np.ndarray, y_score: np.ndarray, path: str) -> None:
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    pr_auc = average_precision_score(y_true, y_score)
    baseline = np.mean(y_true)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(recall, precision, label=f"PR (PR-AUC = {pr_auc:.3f})")
    ax.axhline(baseline, linestyle="--", color="gray", label=f"Positive rate baseline ({baseline:.4f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve")
    ax.legend()
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def plot_threshold_curves(y_true: np.ndarray, y_score: np.ndarray, path: str) -> None:
    thresholds = np.linspace(0.01, 0.99, 100)
    precisions, recalls, f1s = [], [], []
    for t in thresholds:
        m = compute_metrics(y_true, y_score, t)
        precisions.append(m["precision"])
        recalls.append(m["recall"])
        f1s.append(m["f1"])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(thresholds, precisions, label="Precision")
    ax.plot(thresholds, recalls, label="Recall")
    ax.plot(thresholds, f1s, label="F1")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Score")
    ax.set_title("Precision / Recall / F1 vs Threshold")
    ax.legend()
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def never_fails_baseline(df: pd.DataFrame) -> np.ndarray:
    """Predicts 0 for every row (the 'accuracy trap' baseline)."""
    return np.zeros(len(df))


def rule_baseline(df: pd.DataFrame) -> np.ndarray:
    """Predicts 1 when smart_5_raw > 0 or smart_197_raw > 0 (whichever columns exist)."""
    pred = pd.Series(0, index=df.index)
    if "smart_5_raw" in df.columns:
        pred = pred | (df["smart_5_raw"].fillna(0) > 0).astype(int)
    if "smart_197_raw" in df.columns:
        pred = pred | (df["smart_197_raw"].fillna(0) > 0).astype(int)
    return pred.to_numpy()


if __name__ == "__main__":
    from src.config import load_config
    from src.split import assign_splits

    cfg = load_config()
    features_path = Path(cfg["paths"]["processed"]) / "features.parquet"
    features_df = pd.read_parquet(features_path)
    splits = assign_splits(features_df, cfg)
    val_df = splits["validation"]

    y_true = val_df["label_30d"].to_numpy()

    rows = []
    for name, preds in [
        ("never_fails", never_fails_baseline(val_df)),
        ("rule_baseline", rule_baseline(val_df)),
    ]:
        metrics = compute_metrics(y_true, preds, threshold=0.5)
        metrics["baseline"] = name
        rows.append(metrics)

    rule_scored = val_df.assign(_score=rule_baseline(val_df))
    recall_top_k = recall_at_top_k_per_day(rule_scored, "_score", "label_30d", cfg["alert_budget_k"])
    rows[1]["recall_at_top_k"] = recall_top_k
    rows[0]["recall_at_top_k"] = 0.0

    comparison = pd.DataFrame(rows).set_index("baseline")
    reports_dir = Path(cfg["paths"]["reports"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(reports_dir / "baselines.csv")

    print(comparison.to_string())
    never_fails_acc = rows[0]["accuracy"]
    print(
        f"Never-fails baseline has accuracy {never_fails_acc:.2%} but catches 0 failures"
    )
