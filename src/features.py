"""Feature engineering and a leak-free preprocessing pipeline (src/features.py).

History and context features use only rows on or before the current date, so nothing
here can see the future. The preprocessing pipeline (TrainOnlyCleaner + imputer + scaler)
is fitted on TRAIN data only; cross-validation refits it per fold.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# Attributes that get rolling 7/14-day diffs.
HISTORY_ATTRS = [
    "smart_5_raw",
    "smart_187_raw",
    "smart_188_raw",
    "smart_197_raw",
    "smart_198_raw",
    "smart_194_raw",
]
# Attributes that get a "days since first non-zero" feature.
DAYS_SINCE_ATTRS = ["smart_5_raw", "smart_187_raw", "smart_197_raw", "smart_198_raw"]
# Attributes compared against the same-day, same-model average.
CONTEXT_ATTRS = HISTORY_ATTRS

NON_FEATURE_COLS = {"serial_number", "date", "model", "failure", "quarter", "label_30d", "capacity_bytes"}
LOCATION_COLS = {"datacenter", "cluster_id", "vault_id", "pod_id", "pod_slot_num"}


def add_history_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add 7/14-day diffs and days-since-first-nonzero for key SMART attributes.

    Implemented as a self-merge of each row against the same drive's row N days earlier,
    so a row only ever gains information from its own drive's PAST, never the future.
    """
    df = df.sort_values(["serial_number", "date"]).reset_index(drop=True)
    out = df.copy()
    attrs = [c for c in HISTORY_ATTRS if c in df.columns]
    base = df[["serial_number", "date"] + attrs].copy()

    for lag_days in (7, 14):
        shifted = base.copy()
        shifted["date"] = shifted["date"] + pd.Timedelta(days=lag_days)
        rename_map = {c: f"__lag{lag_days}_{c}" for c in attrs}
        shifted = shifted.rename(columns=rename_map)
        out = out.merge(
            shifted[["serial_number", "date"] + list(rename_map.values())],
            on=["serial_number", "date"],
            how="left",
        )
        for c in attrs:
            lag_col = rename_map[c]
            out[f"{c}_diff{lag_days}"] = out[c] - out[lag_col]
            out = out.drop(columns=[lag_col])

    days_since_attrs = [c for c in DAYS_SINCE_ATTRS if c in df.columns]
    for c in days_since_attrs:
        nonzero_rows = df.loc[df[c] > 0, ["serial_number", "date"]]
        first_nonzero_date = nonzero_rows.groupby("serial_number")["date"].min().rename("__first_nonzero")
        out = out.merge(first_nonzero_date, on="serial_number", how="left")
        days_since = (out["date"] - out["__first_nonzero"]).dt.days
        # Negative would mean "first non-zero is in the future": not yet known, so NaN.
        out[f"days_since_first_{c}"] = days_since.where(days_since >= 0)
        out = out.drop(columns=["__first_nonzero"])

    return out


def add_context_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add same-day/same-model deviation, drive age and power-on-days features."""
    out = df.copy()
    attrs = [c for c in CONTEXT_ATTRS if c in df.columns]
    if attrs:
        # Only same-date rows are averaged, so this never looks into the future.
        date_model_means = out.groupby(["model", "date"])[attrs].transform("mean")
        for c in attrs:
            out[f"{c}_dev_model"] = out[c] - date_model_means[c]

    first_date = out.groupby("serial_number")["date"].transform("min")
    out["drive_age_days"] = (out["date"] - first_date).dt.days

    if "smart_9_raw" in out.columns:
        out["power_on_days"] = out["smart_9_raw"] / 24

    return out


def _encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Convert location/text columns to numeric codes so they can enter the model."""
    out = df.copy()
    if "is_legacy_format" in out.columns:
        mapped = out["is_legacy_format"].map({"true": 1, "false": 0, True: 1, False: 0, "True": 1, "False": 0})
        out["is_legacy_format"] = pd.to_numeric(mapped, errors="coerce")
    for col in ["cluster_id", "vault_id", "pod_id", "pod_slot_num"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    if "datacenter" in out.columns:
        out["datacenter"] = pd.factorize(out["datacenter"])[0].astype(float)
    return out


def get_feature_columns(df: pd.DataFrame, use_location: bool = True) -> list[str]:
    """Every numeric feature column, excluding identity/label columns (and optionally location)."""
    exclude = set(NON_FEATURE_COLS)
    if not use_location:
        exclude |= LOCATION_COLS
    numeric_cols = df.select_dtypes(include=[np.number, "bool"]).columns
    return [c for c in numeric_cols if c not in exclude]


def build_feature_table(df: pd.DataFrame) -> pd.DataFrame:
    """Encode categoricals, then build history and context features for one drive model."""
    out = _encode_categoricals(df)
    out = add_history_features(out)
    out = add_context_features(out)
    return out


class TrainOnlyCleaner(BaseEstimator, TransformerMixin):
    """Drop constant/duplicated columns, clip outliers and log-transform heavy tails.

    This must be a pipeline step (not a one-off script): cross-validation refits the whole
    pipeline on each fold's training part, so the dropped columns, clip limits and log-column
    list are always learned fresh from that fold's training data only. If they were computed
    once outside the pipeline, information from each fold's validation rows (and ultimately
    from the real validation/test split) would leak into the rules used to clean every row.
    """

    def __init__(
        self,
        corr_threshold: float = 0.95,
        skew_threshold: float = 2.0,
        clip_percentiles: tuple[float, float] = (0.1, 99.9),
    ) -> None:
        self.corr_threshold = corr_threshold
        self.skew_threshold = skew_threshold
        self.clip_percentiles = clip_percentiles

    def fit(self, X, y=None):
        X = pd.DataFrame(X).copy()

        # 1. Constant columns (one unique value or fewer).
        nunique = X.nunique(dropna=True)
        self.constant_cols_ = nunique[nunique <= 1].index.tolist()
        remaining = [c for c in X.columns if c not in self.constant_cols_]

        # 2. Highly correlated pairs: drop one, keep the column with fewer nulls,
        #    prefer the raw column over the normalised one on a tie.
        corr = X[remaining].corr(method="spearman")
        null_rates = X[remaining].isna().mean()
        dropped: set[str] = set()
        for i, col_a in enumerate(remaining):
            if col_a in dropped:
                continue
            for col_b in remaining[i + 1 :]:
                if col_b in dropped:
                    continue
                value = corr.loc[col_a, col_b]
                if pd.isna(value) or abs(value) < self.corr_threshold:
                    continue
                if null_rates[col_a] != null_rates[col_b]:
                    drop_col = col_a if null_rates[col_a] > null_rates[col_b] else col_b
                else:
                    a_raw, b_raw = col_a.endswith("_raw"), col_b.endswith("_raw")
                    if a_raw and not b_raw:
                        drop_col = col_b
                    elif b_raw and not a_raw:
                        drop_col = col_a
                    else:
                        drop_col = col_b
                dropped.add(drop_col)
        self.dropped_corr_cols_ = sorted(dropped)
        remaining = [c for c in remaining if c not in dropped]

        # 3. Clipping limits (winsorising outliers) at the configured percentiles.
        lo_p, hi_p = self.clip_percentiles
        self.clip_limits_ = {c: (X[c].quantile(lo_p / 100), X[c].quantile(hi_p / 100)) for c in remaining}

        # 4. Heavy-tailed columns (min >= 0 and skew above threshold, after clipping) get log1p.
        log_cols = []
        for c in remaining:
            lo, hi = self.clip_limits_[c]
            clipped = X[c].clip(lo, hi)
            col_min = clipped.min()
            if pd.notna(col_min) and col_min >= 0:
                skew_val = clipped.skew()
                if pd.notna(skew_val) and skew_val > self.skew_threshold:
                    log_cols.append(c)
        self.log_cols_ = log_cols

        self.remaining_cols_ = remaining
        self.feature_names_out_ = remaining
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        missing = [c for c in self.remaining_cols_ if c not in X.columns]
        if missing:
            raise ValueError(f"TrainOnlyCleaner.transform: missing learned columns: {missing}")

        out = X[self.remaining_cols_].copy()
        for c in self.remaining_cols_:
            lo, hi = self.clip_limits_[c]
            out[c] = out[c].clip(lo, hi)
        for c in self.log_cols_:
            out[c] = np.log1p(out[c])
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_out_)

    def to_dict(self) -> dict[str, Any]:
        return {
            "constant_cols": self.constant_cols_,
            "dropped_corr_cols": self.dropped_corr_cols_,
            "clip_limits": {c: list(v) for c, v in self.clip_limits_.items()},
            "log_cols": self.log_cols_,
        }


def _select_columns(X, cols: list[str]):
    """Select feature_cols from X, as a standalone function so the pipeline is picklable."""
    return pd.DataFrame(X)[cols]


def build_preprocessor(feature_cols: list[str], scale: bool, cfg: dict[str, Any]) -> Pipeline:
    """Unfitted preprocessing pipeline: column select -> TrainOnlyCleaner -> impute (-> scale)."""
    cleaning_cfg = cfg["cleaning"]
    steps = [
        ("select", FunctionTransformer(_select_columns, kw_args={"cols": feature_cols})),
        (
            "cleaner",
            TrainOnlyCleaner(
                corr_threshold=cleaning_cfg["corr_threshold"],
                skew_threshold=cleaning_cfg["skew_threshold"],
                clip_percentiles=tuple(cleaning_cfg["clip_percentiles"]),
            ),
        ),
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ]
    if scale:
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps)


if __name__ == "__main__":
    from pathlib import Path

    from src.config import load_config

    cfg = load_config()
    processed_dir = Path(cfg["paths"]["processed"])
    labelled = pd.read_parquet(processed_dir / "labelled.parquet")
    labelled = labelled.loc[labelled["model"] == cfg["active_model"]].copy()

    feature_table = build_feature_table(labelled)
    feature_table.to_parquet(processed_dir / "features.parquet", index=False)

    n_features = len(get_feature_columns(feature_table))
    print(f"Rows: {len(feature_table)}, Features: {n_features}")
    print("Feature table saved")
