"""Hyperparameter tuning with time-aware CV on the TRAIN split only (src/tune.py)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd

from src.evaluate import compute_metrics
from src.features import get_feature_columns
from src.split import assign_splits, make_cv_folds
from src.train import build_pipeline

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

SEED = 42

_SEARCH_SPACES = {
    "xgb": {
        "max_depth": [3, 4, 5, 6, 8, 10],
        "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
        "n_estimators": [100, 200, 300, 500],
        "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
    },
    "rf": {
        "max_depth": [3, 6, 9, 12, None],
        "min_samples_leaf": [1, 2, 5, 10, 20],
        "n_estimators": [100, 200, 300, 500],
    },
    "lr_l1": {"C": [0.0001, 0.001, 0.01, 0.1, 1, 10, 100]},
    "lr_l2": {"C": [0.0001, 0.001, 0.01, 0.1, 1, 10, 100]},
}

# High std flags an unstable configuration (results vary a lot by time period).
UNSTABLE_STD_THRESHOLD = 0.1


def _sample_params(model_name: str, rng: np.random.RandomState) -> dict[str, Any]:
    space = _SEARCH_SPACES[model_name]
    return {key: values[rng.randint(len(values))] for key, values in space.items()}


def tune_best(cfg: dict[str, Any], n_iter: int = 20) -> dict[str, Any]:
    """Random-search the best model/strategy combo from model_comparison.csv with time-aware CV."""
    reports_dir = Path(cfg["paths"]["reports"])
    comparison = pd.read_csv(reports_dir / "model_comparison.csv")
    best_row = comparison.sort_values("val_pr_auc", ascending=False).iloc[0]
    model_name, strategy = best_row["model"], best_row["strategy"]
    logger.info("Tuning best combination from comparison: %s / %s", model_name, strategy)

    processed_dir = Path(cfg["paths"]["processed"])
    df = pd.read_parquet(processed_dir / "features.parquet")
    df = df.loc[df["model"] == cfg["active_model"]]
    splits = assign_splits(df, cfg)
    train_df, val_df = splits["train"].reset_index(drop=True), splits["validation"]
    feature_cols = get_feature_columns(train_df)
    y_train = train_df["label_30d"].to_numpy()
    y_val = val_df["label_30d"].to_numpy()

    folds = make_cv_folds(train_df, n_folds=4, horizon_days=cfg["horizon_days"])

    rng = np.random.RandomState(SEED)
    mlflow.set_experiment("drive-failure-tuning")

    trials = []
    for trial_idx in range(n_iter):
        params = _sample_params(model_name, rng)
        fold_scores = []
        for train_idx, val_idx in folds:
            pipeline = build_pipeline(model_name, strategy, feature_cols, params=params, cfg=cfg)
            fold_train = train_df.iloc[train_idx]
            fold_val = train_df.iloc[val_idx]
            if strategy == "class_weight" and model_name == "xgb":
                y_fold = fold_train["label_30d"].to_numpy()
                neg, pos = np.bincount(y_fold.astype(int)) if len(np.unique(y_fold)) > 1 else (1, 1)
                pipeline.set_params(model__scale_pos_weight=neg / max(pos, 1))
            pipeline.fit(fold_train[feature_cols], fold_train["label_30d"])
            fold_score = pipeline.predict_proba(fold_val[feature_cols])[:, 1]
            fold_pr_auc = compute_metrics(fold_val["label_30d"].to_numpy(), fold_score, 0.5)["pr_auc"]
            fold_scores.append(fold_pr_auc)

        mean_score = float(np.mean(fold_scores))
        std_score = float(np.std(fold_scores))
        unstable = std_score > UNSTABLE_STD_THRESHOLD

        with mlflow.start_run(run_name=f"trial_{trial_idx}"):
            mlflow.log_params(params)
            mlflow.log_metrics({"cv_mean_pr_auc": mean_score, "cv_std_pr_auc": std_score})

        trials.append({"params": params, "mean_pr_auc": mean_score, "std_pr_auc": std_score, "unstable": unstable})
        logger.info("Trial %d: mean=%.4f std=%.4f unstable=%s", trial_idx, mean_score, std_score, unstable)

    best_trial = max(trials, key=lambda t: t["mean_pr_auc"])
    best_params = best_trial["params"]

    # Refit on the FULL train split and evaluate ONCE on validation (never used to pick params).
    final_pipeline = build_pipeline(model_name, strategy, feature_cols, params=best_params, cfg=cfg)
    if strategy == "class_weight" and model_name == "xgb":
        neg, pos = np.bincount(y_train.astype(int))
        final_pipeline.set_params(model__scale_pos_weight=neg / max(pos, 1))
    final_pipeline.fit(train_df[feature_cols], y_train)

    train_score = final_pipeline.predict_proba(train_df[feature_cols])[:, 1]
    val_score = final_pipeline.predict_proba(val_df[feature_cols])[:, 1]
    train_pr_auc = compute_metrics(y_train, train_score, 0.5)["pr_auc"]
    val_pr_auc = compute_metrics(y_val, val_score, 0.5)["pr_auc"]

    print(
        f"Train PR-AUC: {train_pr_auc:.4f} | Mean CV PR-AUC: {best_trial['mean_pr_auc']:.4f} "
        f"(+/- {best_trial['std_pr_auc']:.4f}) | Validation PR-AUC: {val_pr_auc:.4f}"
    )

    models_dir = Path(cfg["paths"]["models"])
    models_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "pipeline": final_pipeline,
        "feature_cols": feature_cols,
        "active_model": cfg["active_model"],
        "model_name": model_name,
        "strategy": strategy,
        "params": best_params,
        "threshold": None,
    }
    joblib.dump(bundle, models_dir / "model_bundle.joblib")

    return {
        "model_name": model_name,
        "strategy": strategy,
        "best_params": best_params,
        "cv_mean_pr_auc": best_trial["mean_pr_auc"],
        "cv_std_pr_auc": best_trial["std_pr_auc"],
        "train_pr_auc": train_pr_auc,
        "val_pr_auc": val_pr_auc,
    }


if __name__ == "__main__":
    from src.config import load_config

    cfg = load_config()
    result = tune_best(cfg)
    print(result)
