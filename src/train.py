"""Model comparison across algorithms, imbalance strategies and regularisation (src/train.py)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from src.evaluate import compute_metrics, recall_at_top_k_per_day
from src.features import build_preprocessor, get_feature_columns
from src.split import assign_splits

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

SEED = 42
# SMOTE is slow on very large training sets; cap the rows it resamples from.
SMOTE_MAX_ROWS = 500_000


def get_model(name: str, params: dict[str, Any] | None = None):
    """Return a fresh estimator for `name`, with seed 42 and any overriding params."""
    params = dict(params or {})
    if name == "lr_l1":
        defaults = {"penalty": "l1", "solver": "saga", "max_iter": 2000, "random_state": SEED}
        defaults.update(params)
        return LogisticRegression(**defaults)
    if name == "lr_l2":
        defaults = {"penalty": "l2", "solver": "lbfgs", "max_iter": 2000, "random_state": SEED}
        defaults.update(params)
        return LogisticRegression(**defaults)
    if name == "rf":
        defaults = {"n_estimators": 200, "random_state": SEED, "n_jobs": -1}
        defaults.update(params)
        return RandomForestClassifier(**defaults)
    if name == "xgb":
        defaults = {
            "n_estimators": 200,
            "random_state": SEED,
            "n_jobs": -1,
            "eval_metric": "logloss",
        }
        defaults.update(params)
        return XGBClassifier(**defaults)
    raise ValueError(f"Unknown model name: {name}")


class _CappedSMOTE(SMOTE):
    """SMOTE that resamples from at most `max_rows` of the training data, for speed."""

    def __init__(self, max_rows: int = SMOTE_MAX_ROWS, random_state: int = SEED, **kwargs):
        super().__init__(random_state=random_state, **kwargs)
        self.max_rows = max_rows

    def fit_resample(self, X, y):
        if len(X) > self.max_rows:
            rng = np.random.RandomState(self.random_state)
            idx = rng.choice(len(X), size=self.max_rows, replace=False)
            X = X[idx]
            y = np.asarray(y)[idx]
        return super().fit_resample(X, y)


class _SafeRandomUnderSampler(RandomUnderSampler):
    """RandomUnderSampler that no-ops when the minority class already meets the target ratio.

    RandomUnderSampler can only shrink the majority class; if the minority:majority ratio is
    already >= the target (as happens here, since this drive model's failures cluster heavily
    in the train quarter), it has nothing valid to remove and raises. Skipping resampling in
    that case is the correct no-op, not a bug to hide.
    """

    def __init__(self, target_ratio: float = 0.1, random_state: int = SEED):
        super().__init__(sampling_strategy=target_ratio, random_state=random_state)
        self.target_ratio = target_ratio

    def fit_resample(self, X, y):
        y_arr = np.asarray(y).astype(int)
        counts = np.bincount(y_arr)
        if len(counts) < 2 or counts.min() == 0:
            return X, y
        current_ratio = counts.min() / counts.max()
        if current_ratio >= self.target_ratio:
            logger.info(
                "Skipping undersampling: minority ratio %.3f already >= target %.3f",
                current_ratio,
                self.target_ratio,
            )
            return X, y
        return super().fit_resample(X, y)


def build_pipeline(
    model_name: str,
    strategy: str,
    feature_cols: list[str],
    params: dict[str, Any] | None = None,
    cfg: dict[str, Any] | None = None,
) -> ImbPipeline:
    """Build an (unfitted) imblearn pipeline: preprocessor -> optional resampler -> model.

    Using imblearn's Pipeline (not scikit-learn's) ensures SMOTE/undersampling runs only
    inside .fit on the training folds; .predict/.score never resamples, so validation and
    test data are never touched by the resampler.
    """
    cleaning_cfg = cfg["cleaning"] if cfg else {"corr_threshold": 0.95, "skew_threshold": 2.0, "clip_percentiles": [0.1, 99.9]}
    scale = model_name in ("lr_l1", "lr_l2")
    preprocessor = build_preprocessor(feature_cols, scale, {"cleaning": cleaning_cfg})

    model_params = dict(params or {})
    if strategy == "class_weight":
        if model_name in ("lr_l1", "lr_l2", "rf"):
            model_params.setdefault("class_weight", "balanced")
        elif model_name == "xgb":
            # scale_pos_weight depends on the training label ratio; set via pipeline.set_params
            # once y_train is known (see run_comparison), default to 1 (no reweighting) here.
            model_params.setdefault("scale_pos_weight", 1.0)

    model = get_model(model_name, model_params)

    # sklearn/imblearn Pipelines forbid a Pipeline instance as an intermediate step, so the
    # preprocessor's own steps (select, cleaner, imputer, [scaler]) are flattened in here
    # rather than nested as a single "preprocessor" step.
    steps: list[tuple[str, Any]] = list(preprocessor.steps)
    if strategy == "smote":
        steps.append(("smote", _CappedSMOTE(random_state=SEED)))
    elif strategy == "undersample":
        steps.append(("undersample", _SafeRandomUnderSampler(target_ratio=0.1, random_state=SEED)))
    steps.append(("model", model))
    return ImbPipeline(steps)


def run_comparison(cfg: dict[str, Any]) -> pd.DataFrame:
    """Compare models x imbalance strategies on TRAIN/VALIDATION only, logging to MLflow."""
    processed_dir = Path(cfg["paths"]["processed"])
    df = pd.read_parquet(processed_dir / "features.parquet")
    df = df.loc[df["model"] == cfg["active_model"]]
    splits = assign_splits(df, cfg)
    train_df, val_df = splits["train"], splits["validation"]

    feature_cols = get_feature_columns(train_df)
    y_train = train_df["label_30d"].to_numpy()
    y_val = val_df["label_30d"].to_numpy()

    mlflow.set_experiment("drive-failure-model-comparison")

    results = []
    for model_name in ["lr_l1", "lr_l2", "rf", "xgb"]:
        for strategy in ["none", "class_weight", "smote", "undersample"]:
            combo = f"{model_name}_{strategy}"
            logger.info("Running combination: %s", combo)
            try:
                pipeline = build_pipeline(model_name, strategy, feature_cols, cfg=cfg)
                if strategy == "class_weight" and model_name == "xgb":
                    neg, pos = np.bincount(y_train.astype(int))
                    pipeline.set_params(model__scale_pos_weight=neg / max(pos, 1))

                with mlflow.start_run(run_name=combo):
                    pipeline.fit(train_df[feature_cols], y_train)

                    train_score = pipeline.predict_proba(train_df[feature_cols])[:, 1]
                    val_score = pipeline.predict_proba(val_df[feature_cols])[:, 1]

                    train_metrics = compute_metrics(y_train, train_score, threshold=0.5)
                    val_metrics = compute_metrics(y_val, val_score, threshold=0.5)
                    val_recall_top_k = recall_at_top_k_per_day(
                        val_df.assign(_score=val_score), "_score", "label_30d", cfg["alert_budget_k"]
                    )
                    overfit_gap = train_metrics["pr_auc"] - val_metrics["pr_auc"]

                    mlflow.log_params({"model": model_name, "strategy": strategy})
                    mlflow.log_metrics(
                        {
                            "val_pr_auc": val_metrics["pr_auc"],
                            "val_roc_auc": val_metrics["roc_auc"],
                            "val_recall": val_metrics["recall"],
                            "val_precision": val_metrics["precision"],
                            "val_recall_at_top_k": val_recall_top_k,
                            "train_pr_auc": train_metrics["pr_auc"],
                            "overfit_gap": overfit_gap,
                        }
                    )
                    # Pickle format (not skops) because the pipeline contains project-specific
                    # classes (TrainOnlyCleaner, _select_columns) that skops will not trust.
                    mlflow.sklearn.log_model(pipeline, name="model", serialization_format="pickle")

                results.append(
                    {
                        "model": model_name,
                        "strategy": strategy,
                        "val_pr_auc": val_metrics["pr_auc"],
                        "val_roc_auc": val_metrics["roc_auc"],
                        "val_recall": val_metrics["recall"],
                        "val_precision": val_metrics["precision"],
                        "val_f1": val_metrics["f1"],
                        "val_recall_at_top_k": val_recall_top_k,
                        "train_pr_auc": train_metrics["pr_auc"],
                        "overfit_gap": overfit_gap,
                    }
                )
            except Exception as exc:  # noqa: BLE001 - one failed combination must not stop the rest
                logger.error("Combination %s failed: %s", combo, exc)
                continue

    comparison = pd.DataFrame(results).sort_values("val_pr_auc", ascending=False)
    reports_dir = Path(cfg["paths"]["reports"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(reports_dir / "model_comparison.csv", index=False)
    return comparison


def regularisation_study(cfg: dict[str, Any]) -> pd.DataFrame:
    """Validation PR-AUC vs. C for L1/L2, and train-vs-validation gap vs. tree depth."""
    processed_dir = Path(cfg["paths"]["processed"])
    df = pd.read_parquet(processed_dir / "features.parquet")
    df = df.loc[df["model"] == cfg["active_model"]]
    splits = assign_splits(df, cfg)
    train_df, val_df = splits["train"], splits["validation"]
    feature_cols = get_feature_columns(train_df)
    y_train = train_df["label_30d"].to_numpy()
    y_val = val_df["label_30d"].to_numpy()

    reports_dir = Path(cfg["paths"]["reports"])
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    c_values = np.logspace(-4, 2, 7)
    reg_rows = []
    fitted_l1_by_c = {}
    for penalty in ["lr_l1", "lr_l2"]:
        for c in c_values:
            pipeline = build_pipeline(penalty, "class_weight", feature_cols, params={"C": c}, cfg=cfg)
            pipeline.fit(train_df[feature_cols], y_train)
            val_score = pipeline.predict_proba(val_df[feature_cols])[:, 1]
            val_pr_auc = compute_metrics(y_val, val_score, 0.5)["pr_auc"]

            n_nonzero = None
            if penalty == "lr_l1":
                coefs = pipeline.named_steps["model"].coef_.ravel()
                n_nonzero = int(np.sum(coefs != 0))
                fitted_l1_by_c[c] = (pipeline, coefs)

            reg_rows.append({"penalty": penalty, "C": c, "val_pr_auc": val_pr_auc, "n_nonzero_coefs": n_nonzero})

    reg_df = pd.DataFrame(reg_rows)

    fig, ax = plt.subplots(figsize=(8, 5))
    for penalty, group in reg_df.groupby("penalty"):
        ax.plot(group["C"], group["val_pr_auc"], marker="o", label=penalty)
    ax.set_xscale("log")
    ax.set_xlabel("C (= 1/lambda)")
    ax.set_ylabel("Validation PR-AUC")
    ax.set_title("Regularisation Strength vs Validation PR-AUC")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "regularisation_c_vs_prauc.png")
    plt.close(fig)

    best_l1_c = reg_df.loc[reg_df["penalty"] == "lr_l1", "val_pr_auc"].idxmax()
    best_c = reg_df.loc[best_l1_c, "C"]
    best_pipeline, best_coefs = fitted_l1_by_c[best_c]

    # The fitted coefficients are indexed by the POST-preprocessing feature names (after
    # TrainOnlyCleaner drops columns and SimpleImputer adds missing-value indicators), which
    # is a different, usually longer list than the raw `feature_cols` passed into the pipeline.
    cleaner = best_pipeline.named_steps["cleaner"]
    base_names = [str(c) for c in cleaner.get_feature_names_out()]
    n_indicators = len(best_coefs) - len(base_names)
    final_feature_names = base_names + [f"missing_indicator_{i}" for i in range(max(n_indicators, 0))]

    selected_features = pd.DataFrame({"feature": final_feature_names, "coefficient": best_coefs})
    selected_features = selected_features.loc[selected_features["coefficient"] != 0]
    selected_features["abs_coefficient"] = selected_features["coefficient"].abs()
    selected_features = selected_features.sort_values("abs_coefficient", ascending=False)
    selected_features.to_csv(reports_dir / "l1_selected_features.csv", index=False)

    depth_rows = []
    for tree_model in ["rf", "xgb"]:
        for depth in [3, 6, 12]:
            param_name = "max_depth"
            pipeline = build_pipeline(tree_model, "class_weight", feature_cols, params={param_name: depth}, cfg=cfg)
            pipeline.fit(train_df[feature_cols], y_train)
            train_score = pipeline.predict_proba(train_df[feature_cols])[:, 1]
            val_score = pipeline.predict_proba(val_df[feature_cols])[:, 1]
            train_pr_auc = compute_metrics(y_train, train_score, 0.5)["pr_auc"]
            val_pr_auc = compute_metrics(y_val, val_score, 0.5)["pr_auc"]
            depth_rows.append(
                {
                    "model": tree_model,
                    "max_depth": depth,
                    "train_pr_auc": train_pr_auc,
                    "val_pr_auc": val_pr_auc,
                    "gap": train_pr_auc - val_pr_auc,
                }
            )
    pd.DataFrame(depth_rows).to_csv(reports_dir / "tree_depth_gap.csv", index=False)

    return reg_df


if __name__ == "__main__":
    from src.config import load_config

    cfg = load_config()
    comparison = run_comparison(cfg)
    regularisation_study(cfg)

    print(comparison.head(5).to_string(index=False))
    print("Training complete. See reports/ and MLflow")
