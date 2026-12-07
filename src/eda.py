"""Exploratory data analysis on the TRAIN period only (src/eda.py).

Every function here only reads; nothing is modified or fitted. Decisions made from
this analysis are written to reports/eda/eda_findings.md and drive the cleaning and
feature choices made later in src/features.py.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

REPORTS_EDA = Path("reports/eda")

KEY_ATTRS = [
    "smart_5_raw",
    "smart_9_raw",
    "smart_187_raw",
    "smart_188_raw",
    "smart_194_raw",
    "smart_197_raw",
    "smart_198_raw",
]


def load_train(cfg: dict[str, Any]) -> pd.DataFrame:
    """Load labelled.parquet, keep only the active model and the TRAIN-role quarter."""
    processed_dir = Path(cfg["paths"]["processed"])
    df = pd.read_parquet(processed_dir / "labelled.parquet")
    train_quarter = next(k for k, v in cfg["quarters"].items() if v["role"] == "train")
    out = df.loc[(df["model"] == cfg["active_model"]) & (df["quarter"] == train_quarter)].copy()
    logger.info("Loaded %d train rows for model %s", len(out), cfg["active_model"])
    return out


def overview(df: pd.DataFrame) -> dict[str, Any]:
    """High-level summary of the train data."""
    smart_cols = [c for c in df.columns if c.startswith("smart_")]
    failed_drives = df.loc[df["label_30d"] == 1, "serial_number"].nunique()
    return {
        "rows": len(df),
        "drives": df["serial_number"].nunique(),
        "failed_drives": failed_drives,
        "positives": int(df["label_30d"].sum()),
        "positive_rate": float(df["label_30d"].mean()) if len(df) else 0.0,
        "first_date": str(df["date"].min()),
        "last_date": str(df["date"].max()),
        "n_smart_columns": len(smart_cols),
        "dtypes_summary": df.dtypes.astype(str).value_counts().to_dict(),
    }


def class_balance_over_time(df: pd.DataFrame, path: str) -> None:
    """Weekly positive rate and weekly row count, saved as a line chart."""
    weekly = (
        df.set_index("date")
        .resample("W")
        .agg(positive_rate=("label_30d", "mean"), row_count=("label_30d", "count"))
    )

    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.plot(weekly.index, weekly["positive_rate"], color="tab:red", label="Positive rate")
    ax1.set_xlabel("Week")
    ax1.set_ylabel("Positive rate (label_30d = 1)", color="tab:red")
    ax1.set_title("Class Balance Over Time")

    ax2 = ax1.twinx()
    ax2.plot(weekly.index, weekly["row_count"], color="tab:blue", label="Row count")
    ax2.set_ylabel("Row count", color="tab:blue")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def missingness_report(df: pd.DataFrame) -> pd.DataFrame:
    """Null rate of each SMART column overall vs. by label, flagging informative missingness."""
    smart_cols = [c for c in df.columns if c.startswith("smart_")]
    pos = df.loc[df["label_30d"] == 1]
    neg = df.loc[df["label_30d"] == 0]

    rows = []
    for col in smart_cols:
        overall_rate = df[col].isna().mean()
        pos_rate = pos[col].isna().mean() if len(pos) else np.nan
        neg_rate = neg[col].isna().mean() if len(neg) else np.nan
        diff = abs(pos_rate - neg_rate) if pd.notna(pos_rate) and pd.notna(neg_rate) else 0.0
        rows.append(
            {
                "column": col,
                "null_rate_overall": overall_rate,
                "null_rate_label_1": pos_rate,
                "null_rate_label_0": neg_rate,
                "diff": diff,
                "informative_missingness": bool(diff > 0.2),
            }
        )
    result = pd.DataFrame(rows).sort_values("diff", ascending=False)

    top20 = result.head(20)
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(top20["column"], top20["diff"], color="tab:purple")
    ax.set_xlabel("|null rate (label=1) - null rate (label=0)|")
    ax.set_title("Top 20 Columns by Informative Missingness")
    ax.legend(["Null-rate difference"])
    fig.tight_layout()
    REPORTS_EDA.mkdir(parents=True, exist_ok=True)
    fig.savefig(REPORTS_EDA / "missingness_top20.png")
    plt.close(fig)

    return result


def distribution_summary(df: pd.DataFrame, cols: list[str], cfg: dict[str, Any]) -> pd.DataFrame:
    """Per-column distribution summary: min, median, p99, max, zero share, skew, kurtosis."""
    skew_threshold = cfg["cleaning"]["skew_threshold"]
    rows = []
    for col in cols:
        series = df[col].dropna()
        if series.empty:
            continue
        col_min = series.min()
        skewness = stats.skew(series) if len(series) > 2 else 0.0
        rows.append(
            {
                "column": col,
                "min": col_min,
                "median": series.median(),
                "p99": series.quantile(0.99),
                "max": series.max(),
                "zero_share": float((series == 0).mean()),
                "skewness": float(skewness),
                "kurtosis": float(stats.kurtosis(series)) if len(series) > 2 else 0.0,
                "heavy_tailed": bool(col_min >= 0 and skewness > skew_threshold),
            }
        )
    return pd.DataFrame(rows)


def compare_failing_vs_healthy(df: pd.DataFrame, key_cols: list[str], path: str) -> pd.DataFrame:
    """Median/mean of key attributes for failing vs. healthy rows, with box plots."""
    key_cols = [c for c in key_cols if c in df.columns]
    rows = []
    n_cols = max(len(key_cols), 1)
    fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 5), squeeze=False)

    for i, col in enumerate(key_cols):
        pos = df.loc[df["label_30d"] == 1, col].dropna()
        neg = df.loc[df["label_30d"] == 0, col].dropna()
        rows.append(
            {
                "column": col,
                "median_label_1": pos.median() if len(pos) else np.nan,
                "mean_label_1": pos.mean() if len(pos) else np.nan,
                "median_label_0": neg.median() if len(neg) else np.nan,
                "mean_label_0": neg.mean() if len(neg) else np.nan,
            }
        )
        ax = axes[0][i]
        heavy_tailed = (neg.min() if len(neg) else 0) >= 0 and stats.skew(neg) > 2.0 if len(neg) > 2 else False
        ax.boxplot([neg, pos], labels=["Healthy (0)", "Failing (1)"])
        if heavy_tailed:
            ax.set_yscale("log")
        ax.set_title(col)
        ax.set_ylabel("Value" + (" (log scale)" if heavy_tailed else ""))

    fig.suptitle("Failing vs Healthy Drives: Key SMART Attributes")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)

    return pd.DataFrame(rows)


def trend_before_failure(df: pd.DataFrame, key_cols: list[str], path: str, window: int = 60) -> None:
    """Mean of key attributes vs. days before a failed drive's last day (recent history only).

    We look backwards from each failed drive's last recorded day because that is the only
    reference point every failing drive shares; comparing calendar dates would mix drives
    that failed at different times.
    """
    key_cols = [c for c in key_cols if c in df.columns]
    failed_serials = df.loc[df["label_30d"] == 1, "serial_number"].unique()
    failed_df = df.loc[df["serial_number"].isin(failed_serials)].copy()
    if failed_df.empty:
        logger.warning("No failed drives found for trend_before_failure; skipping.")
        return

    last_date_per_drive = failed_df.groupby("serial_number")["date"].transform("max")
    failed_df["days_before_end"] = (last_date_per_drive - failed_df["date"]).dt.days
    failed_df = failed_df.loc[failed_df["days_before_end"] <= window]

    healthy_means = {col: df.loc[df["label_30d"] == 0, col].mean() for col in key_cols}

    n_cols = max(len(key_cols), 1)
    fig, axes = plt.subplots(n_cols, 1, figsize=(8, 3.5 * n_cols), squeeze=False)
    for i, col in enumerate(key_cols):
        trend = failed_df.groupby("days_before_end")[col].mean().sort_index(ascending=False)
        ax = axes[i][0]
        ax.plot(trend.index, trend.values, label=f"{col} (failing drives)")
        ax.axhline(healthy_means[col], color="gray", linestyle="--", label="Healthy mean")
        ax.axvline(30, color="red", linestyle=":", label="30-day horizon")
        ax.set_xlabel("Days before drive's last day")
        ax.set_ylabel(col)
        ax.invert_xaxis()
        ax.legend()
    fig.suptitle("SMART Trends Before Failure")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def correlation_report(df: pd.DataFrame, cols: list[str], threshold: float) -> pd.DataFrame:
    """Column pairs whose absolute Spearman correlation is >= threshold."""
    numeric_df = df[cols].select_dtypes(include=[np.number])
    corr = numeric_df.corr(method="spearman")

    pairs = []
    seen = set()
    for col_a in corr.columns:
        for col_b in corr.columns:
            if col_a == col_b or (col_b, col_a) in seen:
                continue
            seen.add((col_a, col_b))
            value = corr.loc[col_a, col_b]
            if pd.notna(value) and abs(value) >= threshold:
                pairs.append({"column_a": col_a, "column_b": col_b, "spearman_corr": value})
    pairs_df = pd.DataFrame(pairs).sort_values("spearman_corr", key=abs, ascending=False)

    null_rates = numeric_df.isna().mean().sort_values()
    low_null_cols = null_rates.head(30).index.tolist()
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(corr.loc[low_null_cols, low_null_cols], cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(low_null_cols)))
    ax.set_xticklabels(low_null_cols, rotation=90, fontsize=6)
    ax.set_yticks(range(len(low_null_cols)))
    ax.set_yticklabels(low_null_cols, fontsize=6)
    ax.set_title("Spearman Correlation Heatmap (30 lowest-null columns)")
    fig.colorbar(im, ax=ax, label="Spearman correlation")
    fig.tight_layout()
    REPORTS_EDA.mkdir(parents=True, exist_ok=True)
    fig.savefig(REPORTS_EDA / "correlation_heatmap.png")
    plt.close(fig)

    return pairs_df


def target_association(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Single-feature ROC-AUC and PR-AUC of each column against label_30d."""
    y = df["label_30d"].values
    rows = []
    for col in cols:
        series = df[col]
        if series.isna().all():
            continue
        filled = series.fillna(series.median())
        try:
            roc_auc = roc_auc_score(y, filled)
            pr_auc = average_precision_score(y, filled)
        except ValueError:
            continue
        rows.append({"column": col, "roc_auc": roc_auc, "pr_auc": pr_auc})
    result = pd.DataFrame(rows).sort_values("pr_auc", ascending=False)

    top20 = result.head(20)
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(top20["column"], top20["pr_auc"], color="tab:green")
    ax.set_xlabel("Single-feature PR-AUC vs label_30d")
    ax.set_title("Top 20 Features by Target Association")
    ax.legend(["PR-AUC"])
    fig.tight_layout()
    REPORTS_EDA.mkdir(parents=True, exist_ok=True)
    fig.savefig(REPORTS_EDA / "target_association_top20.png")
    plt.close(fig)

    return result


def leakage_scan(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Flag columns with suspiciously strong single-feature association or skewed missingness."""
    y = df["label_30d"].values
    pos = df.loc[df["label_30d"] == 1]
    neg = df.loc[df["label_30d"] == 0]
    rows = []
    for col in cols:
        series = df[col]
        if series.isna().all():
            continue
        filled = series.fillna(series.median())
        try:
            roc_auc = roc_auc_score(y, filled)
        except ValueError:
            continue

        pos_non_null = pos[col].notna().mean() if len(pos) else 0.0
        neg_non_null = neg[col].notna().mean() if len(neg) else 0.0
        skewed_missingness = neg_non_null < 0.02 and pos_non_null > 0.5

        suspicious = roc_auc > 0.98 or roc_auc < 0.02 or skewed_missingness
        if suspicious:
            rows.append(
                {
                    "column": col,
                    "roc_auc": roc_auc,
                    "non_null_rate_label_1": pos_non_null,
                    "non_null_rate_label_0": neg_non_null,
                    "flag": "suspected leakage: investigate before use",
                }
            )
    return pd.DataFrame(rows)


def group_analysis(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Positive rate and row count by location, format flag and drive age bucket."""
    results: dict[str, pd.DataFrame] = {}

    def _rate_by(group_col: str, min_rows: int = 1000, top_n: int | None = None) -> pd.DataFrame:
        grouped = df.groupby(group_col).agg(
            positive_rate=("label_30d", "mean"), row_count=("label_30d", "count")
        )
        grouped = grouped.loc[grouped["row_count"] >= min_rows].sort_values("row_count", ascending=False)
        if top_n:
            grouped = grouped.head(top_n)
        return grouped.reset_index()

    if "datacenter" in df.columns:
        results["by_datacenter"] = _rate_by("datacenter")
    if "vault_id" in df.columns:
        results["by_vault_id"] = _rate_by("vault_id", top_n=15)
    if "pod_id" in df.columns:
        results["by_pod_id"] = _rate_by("pod_id", top_n=15)
    if "is_legacy_format" in df.columns:
        results["by_is_legacy_format"] = _rate_by("is_legacy_format", min_rows=1)

    if "serial_number" in df.columns:
        first_date = df.groupby("serial_number")["date"].transform("min")
        age_months = ((df["date"] - first_date).dt.days // 30).clip(lower=0)
        age_df = df.assign(age_bucket_months=age_months)
        results["by_drive_age_months"] = (
            age_df.groupby("age_bucket_months")
            .agg(positive_rate=("label_30d", "mean"), row_count=("label_30d", "count"))
            .reset_index()
        )

    for name, table in results.items():
        fig, ax = plt.subplots(figsize=(8, 5))
        x_col = table.columns[0]
        ax.bar(table[x_col].astype(str), table["positive_rate"], color="tab:orange")
        ax.set_xlabel(x_col)
        ax.set_ylabel("Positive rate")
        ax.set_title(f"Positive Rate by {x_col}")
        ax.tick_params(axis="x", rotation=90)
        fig.tight_layout()
        REPORTS_EDA.mkdir(parents=True, exist_ok=True)
        fig.savefig(REPORTS_EDA / f"{name}.png")
        plt.close(fig)
        table.to_csv(REPORTS_EDA / f"{name}.csv", index=False)

    return results


def write_findings(cfg: dict[str, Any], results: dict[str, Any]) -> None:
    """Write reports/eda/eda_findings.md summarising every analysis above."""
    ov = results["overview"]
    heavy_tailed = results["distribution"].loc[results["distribution"]["heavy_tailed"], "column"].tolist()
    corr_pairs = results["correlation"]
    informative_missing = results["missingness"].loc[
        results["missingness"]["informative_missingness"], "column"
    ].tolist()
    top_features = results["target_association"].head(10)
    leakage_flags = results["leakage"]

    lines = [
        "# EDA Findings",
        "",
        f"Data source: Backblaze Drive Stats (backblaze.com/drivestats). Model: {cfg['active_model']}.",
        "",
        "## Dataset overview",
        f"- Rows: {ov['rows']:,}, Drives: {ov['drives']:,}, Failed drives: {ov['failed_drives']:,}",
        f"- Date range: {ov['first_date']} to {ov['last_date']}",
        f"- SMART columns: {ov['n_smart_columns']}",
        "",
        "## Class imbalance",
        f"- Positive rate: {ov['positive_rate']:.4%} ({ov['positives']:,} positive rows)",
        "- Accuracy is meaningless here; a model predicting 'never fails' scores far above 99%.",
        "",
        "## Heavy-tailed columns",
        f"- {len(heavy_tailed)} columns flagged heavy-tailed (min >= 0, skew above threshold): "
        + ", ".join(heavy_tailed[:15]) + ("..." if len(heavy_tailed) > 15 else ""),
        "",
        "## Highly correlated pairs",
        f"- {len(corr_pairs)} column pairs exceed the correlation threshold "
        f"({cfg['cleaning']['corr_threshold']}).",
        "",
        "## Informative missingness",
        f"- {len(informative_missing)} SMART columns have a null-rate difference > 0.2 between "
        "label_30d=1 and label_30d=0 rows: " + ", ".join(informative_missing[:15]),
        "",
        "## Top associated features (by single-feature PR-AUC)",
    ]
    for _, row in top_features.iterrows():
        lines.append(f"- {row['column']}: PR-AUC={row['pr_auc']:.3f}, ROC-AUC={row['roc_auc']:.3f}")

    lines += [
        "",
        "## Leakage flags",
    ]
    if leakage_flags.empty:
        lines.append("- None found by the automated scan. Still review manually before training.")
    else:
        for _, row in leakage_flags.iterrows():
            lines.append(f"- {row['column']}: ROC-AUC={row['roc_auc']:.3f} - {row['flag']}")

    lines += [
        "",
        "## Location observations",
        "- See reports/eda/by_datacenter.csv, by_vault_id.csv, by_pod_id.csv for positive-rate "
        "skew across location groups; reviewed further in the ablation step (FR-17).",
        "",
        "## Decisions for cleaning and feature engineering",
        f"- Clip and log-transform heavy-tailed columns in TrainOnlyCleaner "
        f"(skew_threshold={cfg['cleaning']['skew_threshold']}).",
        f"- Drop one column from each highly correlated pair (threshold={cfg['cleaning']['corr_threshold']}).",
        "- Keep informative-missingness columns but add missing-value indicators at imputation time.",
        "- Investigate every leakage-flagged column before including it in the feature table.",
        "- Carry location columns into the ablation study (FR-17) rather than deciding here.",
    ]

    REPORTS_EDA.mkdir(parents=True, exist_ok=True)
    with open(REPORTS_EDA / "eda_findings.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    from src.config import load_config

    cfg = load_config()
    train_df = load_train(cfg)
    smart_cols = [c for c in train_df.columns if c.startswith("smart_")]

    REPORTS_EDA.mkdir(parents=True, exist_ok=True)

    ov = overview(train_df)
    class_balance_over_time(train_df, str(REPORTS_EDA / "class_balance_over_time.png"))
    missingness = missingness_report(train_df)
    missingness.to_csv(REPORTS_EDA / "missingness_report.csv", index=False)

    distribution = distribution_summary(train_df, smart_cols, cfg)
    distribution.to_csv(REPORTS_EDA / "distribution_summary.csv", index=False)

    compare_failing_vs_healthy(train_df, KEY_ATTRS, str(REPORTS_EDA / "failing_vs_healthy.png"))
    trend_before_failure(train_df, KEY_ATTRS, str(REPORTS_EDA / "trend_before_failure.png"))

    correlation = correlation_report(train_df, smart_cols, cfg["cleaning"]["corr_threshold"])
    correlation.to_csv(REPORTS_EDA / "correlation_pairs.csv", index=False)

    target_assoc = target_association(train_df, smart_cols)
    target_assoc.to_csv(REPORTS_EDA / "target_association.csv", index=False)

    leakage = leakage_scan(train_df, smart_cols)
    leakage.to_csv(REPORTS_EDA / "leakage_flags.csv", index=False)

    group_analysis(train_df)

    write_findings(
        cfg,
        {
            "overview": ov,
            "distribution": distribution,
            "missingness": missingness,
            "correlation": correlation,
            "target_association": target_assoc,
            "leakage": leakage,
        },
    )

    print("EDA complete. Read reports/eda/eda_findings.md before building features")
