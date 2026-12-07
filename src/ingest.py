"""Ingest raw Backblaze CSVs into small per-quarter Parquet files for the selected drive models.

Uses DuckDB to filter and read the CSVs; only the filtered result is materialised in pandas.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from src.profile import read_quarter_sql

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def _quote_list(values: list[str]) -> str:
    """Build a SQL IN-list literal from a list of strings, escaping single quotes."""
    return ", ".join("'" + v.replace("'", "''") + "'" for v in values)


def select_drives(cfg: dict[str, Any]) -> set[str]:
    """Return the serial numbers to keep: every failed drive, plus a deterministic sample
    of healthy drives (sampled by drive, never by row, so the same drives are kept across
    every quarter and every run).
    """
    models_list = cfg["selected_models"]
    if not models_list:
        raise ValueError("cfg['selected_models'] is empty. Run src/profile.py and choose models first.")
    quoted_models = _quote_list(models_list)

    con = duckdb.connect()
    all_serials: set[str] = set()
    failed_serials: set[str] = set()

    for quarter_key, quarter_cfg in cfg["quarters"].items():
        base_sql = read_quarter_sql(quarter_cfg["path"])
        logger.info("Scanning quarter %s for drive serial numbers", quarter_key)
        df = con.sql(
            f"""
            SELECT serial_number, max(failure) AS any_failure
            FROM {base_sql}
            WHERE model IN ({quoted_models})
            GROUP BY serial_number
            """
        ).df()
        all_serials.update(df["serial_number"].tolist())
        failed_serials.update(df.loc[df["any_failure"] == 1, "serial_number"].tolist())

    healthy_serials = all_serials - failed_serials
    seed = cfg["seed"]
    fraction = cfg["healthy_sample_fraction"]
    threshold = int(fraction * 10_000)

    def keep_healthy(serial: str) -> bool:
        digest = hashlib.md5(f"{serial}_{seed}".encode()).hexdigest()
        return (int(digest, 16) % 10_000) < threshold

    sampled_healthy = {s for s in healthy_serials if keep_healthy(s)}
    keep_serials = failed_serials | sampled_healthy

    logger.info(
        "Drives kept: %d failed + %d healthy sampled (of %d healthy) = %d total",
        len(failed_serials),
        len(sampled_healthy),
        len(healthy_serials),
        len(keep_serials),
    )
    return keep_serials


def load_quarter(cfg: dict[str, Any], quarter_key: str, keep_serials: set[str]) -> pd.DataFrame:
    """Load one quarter's CSVs, filtered to the selected models and kept serial numbers."""
    con = duckdb.connect()
    folder = cfg["quarters"][quarter_key]["path"]
    base_sql = read_quarter_sql(folder)
    quoted_models = _quote_list(cfg["selected_models"])

    # Exclude the filename column (added by read_csv filename=true); keep every data column.
    all_columns = [c for c in con.sql(f"SELECT * FROM {base_sql} LIMIT 0").columns if c != "filename"]
    col_list = ", ".join(f"t.{c}" for c in all_columns)

    keep_df = pd.DataFrame({"serial_number": list(keep_serials)})
    con.register("keep_serials_tbl", keep_df)

    sql = f"""
        SELECT {col_list}
        FROM {base_sql} t
        SEMI JOIN keep_serials_tbl k ON t.serial_number = k.serial_number
        WHERE t.model IN ({quoted_models})
    """
    df = con.sql(sql).df()
    rows_read = len(df)

    df = df.drop_duplicates(subset=["date", "serial_number"], keep="first")
    df["quarter"] = quarter_key
    df = df.sort_values(["serial_number", "date"]).reset_index(drop=True)

    # Enforce dtypes explicitly (PRD rule: never rely on implicit inference for these).
    df["date"] = pd.to_datetime(df["date"])
    df["serial_number"] = df["serial_number"].astype(str)
    df["model"] = df["model"].astype(str)
    df["capacity_bytes"] = df["capacity_bytes"].astype("int64")

    logger.info("Quarter %s: rows read %d, rows kept after de-dup %d", quarter_key, rows_read, len(df))
    return df


def select_feature_columns(train_df: pd.DataFrame, max_null_rate: float) -> list[str]:
    """Return SMART columns whose null rate in TRAIN data is below max_null_rate.

    Run once per drive model: `train_df` must already be filtered to a single model.
    """
    smart_cols = [c for c in train_df.columns if c.startswith("smart_")]
    kept = []
    for col in smart_cols:
        null_rate = train_df[col].isna().mean()
        if null_rate < 1.0 and null_rate < max_null_rate:
            kept.append(col)
    return kept


if __name__ == "__main__":
    from src.config import load_config

    cfg = load_config()
    keep_serials = select_drives(cfg)

    quarter_dfs = {quarter_key: load_quarter(cfg, quarter_key, keep_serials) for quarter_key in cfg["quarters"]}

    train_quarter_key = next(k for k, v in cfg["quarters"].items() if v["role"] == "train")
    train_df = quarter_dfs[train_quarter_key]

    reports_dir = Path(cfg["paths"]["reports"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Feature columns are selected from the TRAIN quarter only, per drive model.
    kept_columns_union: set[str] = set()
    for model_name in cfg["selected_models"]:
        model_train_df = train_df[train_df["model"] == model_name]
        kept_cols = select_feature_columns(model_train_df, cfg["max_null_rate"])
        with open(reports_dir / f"feature_columns_{model_name}.json", "w", encoding="utf-8") as f:
            json.dump(kept_cols, f, indent=2)
        kept_columns_union.update(kept_cols)
        logger.info("Model %s: kept %d SMART columns", model_name, len(kept_cols))

    identity_cols = ["date", "serial_number", "model", "capacity_bytes"]
    location_cols = ["datacenter", "cluster_id", "vault_id", "pod_id", "pod_slot_num"]
    other_cols = ["is_legacy_format", "failure", "quarter"]
    final_cols = identity_cols + location_cols + other_cols + sorted(kept_columns_union)

    processed_dir = Path(cfg["paths"]["processed"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    ingestion_report: dict[str, dict[str, int]] = {}
    for quarter_key, df in quarter_dfs.items():
        cols_present = [c for c in final_cols if c in df.columns]
        out_df = df[cols_present]
        out_path = processed_dir / f"{quarter_key}.parquet"
        out_df.to_parquet(out_path, index=False)
        ingestion_report[quarter_key] = {
            "rows": int(len(out_df)),
            "drives": int(out_df["serial_number"].nunique()),
            "failures": int(out_df["failure"].sum()),
        }
        logger.info("Saved %s: %d rows", out_path, len(out_df))

    with open(reports_dir / "ingestion_report.json", "w", encoding="utf-8") as f:
        json.dump(ingestion_report, f, indent=2)

    print("Ingestion complete. Parquet files saved to data/processed/")
