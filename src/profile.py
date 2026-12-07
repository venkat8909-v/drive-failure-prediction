"""Profile raw Backblaze CSVs with DuckDB to choose which drive model(s) to use.

This module never loads raw row-level data into pandas. DuckDB reads the CSVs
directly off disk and only small aggregated results are returned as DataFrames.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

# Identity columns given explicit types; every other column is auto-detected by DuckDB.
_EXPLICIT_TYPES = (
    "{'date': 'DATE', 'serial_number': 'VARCHAR', 'model': 'VARCHAR', "
    "'capacity_bytes': 'BIGINT', 'failure': 'INTEGER'}"
)


def _quote_list(values: list[str]) -> str:
    """Build a SQL IN-list literal from a list of strings, escaping single quotes."""
    return ", ".join("'" + v.replace("'", "''") + "'" for v in values)


def read_quarter_sql(folder: str) -> str:
    """Return a DuckDB SQL fragment (a read_csv call) over every CSV in `folder`.

    Uses union_by_name so files with slightly different column order/sets still
    align by column name, and filename=true so the source file is traceable.
    """
    folder_glob = str(Path(folder) / "*.csv").replace("\\", "/")
    return (
        f"read_csv('{folder_glob}', union_by_name=true, filename=true, "
        f"types={_EXPLICIT_TYPES}, dateformat='%Y-%m-%d')"
    )


def classify_drive_type(model: str, cfg: dict[str, Any]) -> str:
    """Classify a drive model as 'SSD' if its name contains any SSD pattern, else 'HDD'."""
    model_upper = (model or "").upper()
    for pattern in cfg["ssd_model_patterns"]:
        if pattern.upper() in model_upper:
            return "SSD"
    return "HDD"


def profile_models(cfg: dict[str, Any]) -> pd.DataFrame:
    """Return one row per (quarter, model) with drive counts, drive-days and failures."""
    con = duckdb.connect()
    rows = []
    for quarter_key, quarter_cfg in cfg["quarters"].items():
        folder = quarter_cfg["path"]
        logger.info("Profiling quarter %s (%s)", quarter_key, folder)
        sql = f"""
            SELECT
                model,
                count(DISTINCT serial_number) AS distinct_drives,
                count(*) AS drive_days,
                sum(failure) AS failures,
                mode(capacity_bytes) AS common_capacity_bytes
            FROM {read_quarter_sql(folder)}
            GROUP BY model
        """
        quarter_df = con.sql(sql).df()
        quarter_df["quarter"] = quarter_key
        rows.append(quarter_df)
        logger.info("Quarter %s: %d distinct models", quarter_key, len(quarter_df))

    result = pd.concat(rows, ignore_index=True)
    result["drive_type"] = result["model"].apply(lambda m: classify_drive_type(m, cfg))
    return result[
        [
            "quarter",
            "model",
            "distinct_drives",
            "drive_days",
            "failures",
            "common_capacity_bytes",
            "drive_type",
        ]
    ]


def smart_null_rates(cfg: dict[str, Any]) -> pd.DataFrame:
    """Null rate of every SMART column, computed from TRAIN quarter(s) only.

    Only models with at least cfg["min_drive_days"] rows (in that quarter) are profiled,
    so later feature selection (src/features.py) never leaks information from
    validation or test data.
    """
    con = duckdb.connect()
    train_quarters = [k for k, v in cfg["quarters"].items() if v["role"] == "train"]
    all_rows = []

    for quarter_key in train_quarters:
        folder = cfg["quarters"][quarter_key]["path"]
        base_sql = read_quarter_sql(folder)

        # Discover column names and which models meet the min_drive_days bar.
        columns = con.sql(f"SELECT * FROM {base_sql} LIMIT 0").columns
        smart_cols = [c for c in columns if c.startswith("smart_")]

        model_counts = con.sql(
            f"SELECT model, count(*) AS n FROM {base_sql} GROUP BY model"
        ).df()
        eligible_models = model_counts.loc[
            model_counts["n"] >= cfg["min_drive_days"], "model"
        ].tolist()

        logger.info(
            "Quarter %s: %d/%d models meet min_drive_days=%d",
            quarter_key,
            len(eligible_models),
            len(model_counts),
            cfg["min_drive_days"],
        )

        # One query per quarter (grouped by model) instead of one scan per model: DuckDB
        # has to read the CSVs from disk each time a query runs, so re-scanning per model
        # would mean re-reading the whole quarter dozens of times. Grouping by model still
        # computes count(column)/count(*) per model (never per column), just in one pass.
        quoted_eligible = _quote_list(eligible_models)
        count_exprs = ", ".join(f"count({c}) AS c_{i}" for i, c in enumerate(smart_cols))
        sql = f"""
            SELECT model, count(*) AS n, {count_exprs}
            FROM {base_sql}
            WHERE model IN ({quoted_eligible})
            GROUP BY model
        """
        model_null_counts = con.sql(sql).df()
        for _, row in model_null_counts.iterrows():
            n = row["n"]
            for i, col in enumerate(smart_cols):
                non_null = row[f"c_{i}"]
                null_rate = 1.0 - (non_null / n) if n > 0 else 1.0
                all_rows.append({"model": row["model"], "column": col, "null_rate": null_rate})

    return pd.DataFrame(all_rows, columns=["model", "column", "null_rate"])


def quality_report(cfg: dict[str, Any]) -> pd.DataFrame:
    """One row per (quarter, check, count) data-quality check."""
    con = duckdb.connect()
    rows = []

    for quarter_key, quarter_cfg in cfg["quarters"].items():
        folder = quarter_cfg["path"]
        base_sql = read_quarter_sql(folder)
        logger.info("Quality checks for quarter %s", quarter_key)

        dup_count = con.sql(
            f"""
            SELECT coalesce(sum(cnt - 1), 0) AS dup_rows
            FROM (
                SELECT date, serial_number, count(*) AS cnt
                FROM {base_sql}
                GROUP BY date, serial_number
                HAVING count(*) > 1
            )
            """
        ).df()["dup_rows"].iloc[0]
        rows.append({"quarter": quarter_key, "check": "duplicate_date_serial_rows", "count": int(dup_count)})

        mismatch_count = con.sql(
            f"""
            SELECT count(*) AS n
            FROM {base_sql}
            WHERE CAST(regexp_extract(filename, '(\\d{{4}}-\\d{{2}}-\\d{{2}})', 1) AS DATE) != date
            """
        ).df()["n"].iloc[0]
        rows.append({"quarter": quarter_key, "check": "date_filename_mismatch", "count": int(mismatch_count)})

        bad_capacity = con.sql(
            f"SELECT count(*) AS n FROM {base_sql} WHERE capacity_bytes <= 0"
        ).df()["n"].iloc[0]
        rows.append({"quarter": quarter_key, "check": "capacity_bytes_nonpositive", "count": int(bad_capacity)})

        # Schema drift: compare each file's header to the first file of the quarter.
        files = sorted(Path(folder).glob("*.csv"))
        drift_count = 0
        if files:
            first_cols = set(
                con.sql(
                    f"SELECT * FROM read_csv('{str(files[0]).replace(chr(92), '/')}', "
                    f"union_by_name=true) LIMIT 0"
                ).columns
            )
            for f in files[1:]:
                cols = set(
                    con.sql(
                        f"SELECT * FROM read_csv('{str(f).replace(chr(92), '/')}', "
                        f"union_by_name=true) LIMIT 0"
                    ).columns
                )
                if cols != first_cols:
                    drift_count += 1
        rows.append({"quarter": quarter_key, "check": "schema_drift_files", "count": drift_count})

    return pd.DataFrame(rows, columns=["quarter", "check", "count"])


def rank_candidates(models_df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Rank HDD models by total failures across the train and validation quarters."""
    role_map = {k: v["role"] for k, v in cfg["quarters"].items()}
    hdd_df = models_df[models_df["drive_type"] == "HDD"].copy()
    hdd_df["role"] = hdd_df["quarter"].map(role_map)
    train_val = hdd_df[hdd_df["role"].isin(["train", "validation"])]

    totals = (
        train_val.groupby("model")
        .agg(total_failures=("failures", "sum"), total_drive_days=("drive_days", "sum"))
        .reset_index()
    )

    failures_per_quarter = train_val.pivot_table(
        index="model", columns="quarter", values="failures", fill_value=0
    ).reset_index()
    quarter_cols = [c for c in failures_per_quarter.columns if c != "model"]

    merged = totals.merge(failures_per_quarter, on="model")
    merged["low_failures"] = merged[quarter_cols].lt(cfg["min_failures"]).any(axis=1)
    merged = merged.sort_values("total_failures", ascending=False).reset_index(drop=True)
    return merged


if __name__ == "__main__":
    from src.config import load_config

    cfg = load_config()
    out_dir = Path(cfg["paths"]["reports"]) / "profile"
    out_dir.mkdir(parents=True, exist_ok=True)

    models_summary = profile_models(cfg)
    models_summary.to_csv(out_dir / "models_summary.csv", index=False)

    null_rates = smart_null_rates(cfg)
    null_rates.to_csv(out_dir / "smart_null_rates.csv", index=False)

    quality = quality_report(cfg)
    quality.to_csv(out_dir / "quality_report.csv", index=False)

    candidates = rank_candidates(models_summary, cfg)
    candidates.to_csv(out_dir / "candidate_models.csv", index=False)

    print(candidates.head(10).to_string(index=False))
    print("Profiling complete. Choose the drive models and set them in config.yaml")
