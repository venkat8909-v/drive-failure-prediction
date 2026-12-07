# How to Use These Prompts

Follow this exact process:

1. Open Claude, ChatGPT or GitHub Copilot Chat
2. Start a **new chat for each FILE** (analysis stays in one chat per file, so the tool remembers earlier functions)
3. Paste the **Project Context** at the top of the first prompt of that file (it is marked below)
4. Get the code and copy it into the file
5. Read it and understand what it did
6. Run it and check for errors (each file ends with a "Run check")
7. Only then paste the next prompt

Never paste all prompts at once. Each prompt builds on the previous one. After each file is complete, run the **Test Prompt** at the end in a *different* AI tool.

Where a prompt says "Files already built", paste those function signatures exactly as written. That is how a new chat knows what the earlier files provide.

---

# Project Context (paste at the top of Prompt 1 of every FILE)

```text
I am building a Hard-Drive Failure Early-Warning System using Backblaze Drive Stats data.
For each drive on each day, predict whether the drive fails within the next 30 days.

DATA: 4 quarters of daily CSVs, one folder per quarter, files named YYYY-MM-DD.csv,
about 11 GB per quarter. Columns: date, serial_number, model, capacity_bytes, failure,
datacenter, cluster_id, vault_id, pod_id, pod_slot_num, is_legacy_format, then about 180
columns named smart_<id>_normalized and smart_<id>_raw (most are empty for any one drive
model). failure = 1 only on the drive's last day. The data has both HDDs and SSDs.

QUARTER ROLES: train, validation, test (used only once at the end), drift (optional).

RULES THAT APPLY TO EVERY FILE:
1. HDDs and SSDs are never pooled in one model.
2. Parse date with format %Y-%m-%d. serial_number and model are strings. capacity_bytes is int64.
3. Never load all raw data into memory.
4. Split by time. No feature may use data after the snapshot date.
5. Imputers, scalers, SMOTE and feature selection are fitted on TRAIN only.
6. The test set is evaluated exactly once, at the very end.
7. Seed 42. All paths and settings come from config.yaml, never hard-coded.
8. Python 3.10+, type hints, docstrings, clear comments, logging instead of print.

TECH: pandas, numpy, pyarrow, duckdb, scikit-learn, xgboost, imbalanced-learn,
mlflow, matplotlib, shap, joblib, pyyaml, pytest, fastapi, uvicorn, pydantic, httpx, streamlit.
```

---

# FILE 1 — config.yaml, src/config.py, requirements.txt

## Prompt 1 — Config File and Loader

```text
[Paste Project Context here]

Create the project settings for this system.

1. Write config.yaml with these keys:
- quarters: a dictionary with four entries (q3_2025, q4_2025, q1_2026, q2_2026),
  each with "path" (raw folder, Windows path such as E:\AIML\ML\data_Q3_2025)
  and "role" (train, validation, test, drift)
- paths: processed (data/processed), reports (reports), models (models)
- horizon_days: 30
- seed: 42
- selected_models: [] (list of drive model names, filled in after profiling)
- active_model: "" (the one model this run trains on)
- ssd_model_patterns: ["SSD"] (model names containing these are treated as SSD)
- healthy_sample_fraction: 0.10
- max_null_rate: 0.5
- min_drive_days: 1000
- min_failures: 50
- alert_budget_k: 50 (maximum alerts per day)
- cost_missed_failure: 50000
- cost_false_alarm: 2000
- psi_threshold: 0.2
- api_url: "http://localhost:8000"
- cleaning: corr_threshold 0.95, skew_threshold 2.0, clip_percentiles [0.1, 99.9]

2. Write src/config.py with a function load_config(path="config.yaml") -> dict that:
- loads the YAML file using pyyaml
- raises ValueError listing every missing required key
- raises ValueError if a quarter role is not one of train, validation, test, drift
- raises ValueError if there is not exactly one quarter with role train, validation and test
- returns the dictionary

Add clear comments. Only these two things. Nothing else.
```

## Prompt 2 — requirements.txt

```text
Generate a requirements.txt file for a Python 3.10+ project that uses:
pandas, numpy, pyarrow, duckdb, scikit-learn, xgboost, imbalanced-learn, mlflow,
matplotlib, shap, joblib, pyyaml, pytest, fastapi, uvicorn, pydantic, httpx, streamlit.

Pin exact versions using ==. After I install them I will run pip freeze, so also give me
the two commands to create a virtual environment on Windows and install the file.
Only this. Nothing else.
```

**Run check:** `python -c "from src.config import load_config; print(load_config())"` prints the dictionary. Replace the pinned versions with the real ones from `pip freeze`.

---

# FILE 2 — src/profile.py

Purpose: decide which drive models to use, before any modelling.

## Prompt 3 — Model Summary

```text
[Paste Project Context here]

I am writing src/profile.py. It uses DuckDB to profile the raw CSVs WITHOUT loading
them into memory.

Files already built:
- src/config.py: load_config(path="config.yaml") -> dict
  (cfg["quarters"][key] has "path" and "role"; also cfg["ssd_model_patterns"], cfg["min_drive_days"])

Write a helper read_quarter_sql(folder) -> str that returns a DuckDB SQL fragment which reads
all CSVs in a folder using read_csv with union_by_name=true and filename=true. Give the
identity columns explicit types (serial_number and model VARCHAR, capacity_bytes BIGINT,
failure INTEGER) and parse date with format %Y-%m-%d.

Then write a function classify_drive_type(model, cfg) -> str that returns "SSD" if the model
name contains any pattern from cfg["ssd_model_patterns"] (case-insensitive), otherwise "HDD".

Then write a function profile_models(cfg) -> pd.DataFrame that, for each quarter, returns one
row per (quarter, model) with: distinct drives, drive_days (row count), failures
(sum of failure), most common capacity_bytes, and drive_type.

Important rules:
- Process one quarter at a time
- Never read all CSV data into a pandas DataFrame, only the aggregated result
- Log progress per quarter

Add clear comments. Only these three functions. Nothing else.
```

## Prompt 4 — SMART Null Rates and Quality Report

```text
Continue the same src/profile.py file.

Write two functions.

1. smart_null_rates(cfg) -> pd.DataFrame
- For each quarter whose role is "train" only, and for each model with at least
  cfg["min_drive_days"] rows, calculate the null rate of every smart_*_raw and
  smart_*_normalized column.
- Build the SQL dynamically from the column names found in the files, and use one query
  per model (count(column) / count(*)), not one query per column.
- Return columns: model, column, null_rate.

2. quality_report(cfg) -> pd.DataFrame with one row per (quarter, check, count) for:
- duplicate (date, serial_number) rows
- rows where the date does not match the date in the file name
- rows with capacity_bytes <= 0
- files whose column set differs from the first file of the quarter

Important rules:
- Null rates come from the TRAIN quarter only, so later feature selection cannot leak
- All work stays inside DuckDB, nothing large goes into pandas

Add clear comments. Only these two functions. Nothing else.
```

## Prompt 5 — Candidate Ranking and Main Block

```text
Continue the same src/profile.py file.

1. Write rank_candidates(models_df, cfg) -> pd.DataFrame that:
- keeps only drive_type == "HDD"
- sums failures and drive_days over the quarters with role "train" and "validation"
- keeps failures per quarter as separate columns
- adds a column low_failures = True if any of the train or validation quarters has fewer
  than cfg["min_failures"] failures
- sorts by total failures, highest first

2. Write the main block at the bottom:
if __name__ == "__main__":
- load the config
- call profile_models, smart_null_rates, quality_report, rank_candidates
- save them to reports/profile/models_summary.csv, smart_null_rates.csv,
  quality_report.csv, candidate_models.csv (create the folder if missing)
- print the top 10 candidate models in a clean table
- print "Profiling complete. Choose the drive models and set them in config.yaml"

Add comments. Only these two things.
```

**Run check:** four CSVs appear in `reports/profile/`. Read `candidate_models.csv`, pick the model(s), and put them in `selected_models` and `active_model` in `config.yaml`.

---

# FILE 3 — src/ingest.py

Purpose: turn 45 GB of raw CSVs into small, clean Parquet files for the chosen drive models.

## Prompt 6 — Choose Which Drives to Keep

```text
[Paste Project Context here]

I am writing src/ingest.py. It uses DuckDB to read the raw CSVs and writes small Parquet files.

Files already built:
- src/config.py: load_config(path="config.yaml") -> dict
- src/profile.py: read_quarter_sql(folder) -> str  (DuckDB SQL fragment with explicit types)
- config.yaml has selected_models (list), healthy_sample_fraction, seed, and the quarters

Write a function select_drives(cfg) -> set[str] that returns the serial numbers to keep:
1. Find every serial_number of the selected models that has failure = 1 in ANY quarter. Keep all of them.
2. From the drives that never fail, keep a sample of about cfg["healthy_sample_fraction"],
   chosen by DRIVE (never by row), using a deterministic hash of serial_number and the seed
   so the same drives are kept in every quarter and on every run.
3. Log how many failed drives, how many healthy drives and the total were kept.

Important rules:
- Run inside DuckDB, only the final list of serial numbers goes into Python
- A kept drive keeps ALL its rows in every quarter

Add clear comments. Only this function. Nothing else.
```

## Prompt 7 — Load One Quarter

```text
Continue the same src/ingest.py file.

Write a function load_quarter(cfg, quarter_key, keep_serials) -> pd.DataFrame that:
1. Reads all CSVs of that quarter using read_quarter_sql
2. Keeps only rows where model is in cfg["selected_models"] and serial_number is in keep_serials
3. Drops exact duplicate (date, serial_number) rows, keeping the first
4. Adds a column "quarter" with the quarter_key
5. Sorts by serial_number, then date
6. Returns the DataFrame

Important rules:
- Do not impute, scale or drop any column here
- Check the returned dtypes: date as datetime64, serial_number and model as string, capacity_bytes as int64
- Log rows read and rows kept

Add clear comments. Only this function. Nothing else.
```

## Prompt 8 — Feature Column Selection and Main Block

```text
Continue the same src/ingest.py file.

1. Write select_feature_columns(train_df, max_null_rate) -> list[str] that returns the
   smart_*_raw and smart_*_normalized columns whose null rate in the TRAIN data is below
   max_null_rate. Drop columns that are entirely null. Do this for one drive model at a time.

2. Write the main block at the bottom:
if __name__ == "__main__":
- load the config and call select_drives(cfg)
- for each quarter, call load_quarter
- using only the quarter with role "train", compute the kept columns per model with
  select_feature_columns and save them to reports/feature_columns_<model>.json
- keep identity columns, the location columns, is_legacy_format, failure, quarter and the kept
  SMART columns, and save each quarter to data/processed/<quarter_key>.parquet
- write reports/ingestion_report.json with rows read, rows kept, drives kept and failures kept per quarter
- print "Ingestion complete. Parquet files saved to data/processed/"

Important rule: the kept-column list must come from the train quarter only.

Add comments. Only these two things.
```

**Run check:** one Parquet file per quarter, a few hundred MB in total. Confirm in the report that every failed drive was kept.

---

# FILE 4 — src/labels.py

Purpose: build the target, the most error-prone step in this project.

## Prompt 9 — The 30-Day Label

```text
[Paste Project Context here]

I am writing src/labels.py.

Files already built:
- src/config.py: load_config(path="config.yaml") -> dict
- data/processed/<quarter_key>.parquet files with columns date, serial_number, model, failure,
  quarter, location columns and SMART columns. Rows are daily snapshots of drives.

Write a function add_label(df, horizon_days=30) -> tuple[pd.DataFrame, dict] that takes ALL
quarters concatenated and sorted by serial_number and date, and:
1. Finds each drive's failure_date (the date of the row where failure = 1, otherwise missing)
2. Drops every row on or after the failure date
3. Creates label_30d = 1 if the drive has a failure_date and
   0 < (failure_date - date) days <= horizon_days, otherwise 0
4. Drops rows of drives WITHOUT a failure whose date is within the last horizon_days days of
   the data (we cannot know if they fail soon after the data ends)
5. Returns the labelled DataFrame and a summary dictionary: rows_in, rows_dropped_failure_day_and_after,
   rows_dropped_unlabelable, positives, positive_rate

Important rules:
- Fully vectorised, no loops over rows or drives
- label_30d must never be computed from the same row's failure flag alone
- Add a comment explaining why the last horizon_days days must be dropped

Add clear comments. Only this function. Nothing else.
```

## Prompt 10 — Tests and Main Block

```text
Continue the same src/labels.py file.

1. Write tests/test_labels.py using pytest with small hand-built DataFrames:
- a drive failing on day 10: rows on days 1 to 9 within the horizon get label 1, the failure row is dropped
- a drive failing exactly 31 days after a row: that row gets label 0
- a healthy drive: all labels 0, and its last 30 days are dropped
- positive_rate in the summary matches the data

2. Write the main block at the bottom of labels.py:
if __name__ == "__main__":
- load the config, read all processed Parquet files, concatenate them
- call add_label with cfg["horizon_days"]
- save the result to data/processed/labelled.parquet
- print the summary dictionary and "Labelling complete"

Add comments. Only these two things.
```

**Run check:** `pytest tests/test_labels.py` passes. The positive rate is far below 1%. If it is high, the label is wrong.

---

# FILE 5 — src/eda.py

Purpose: exploratory data analysis on the TRAIN period only. What we learn here decides the cleaning and feature choices in the next file.

## Prompt 11 — Overview, Class Balance and Missingness

```text
[Paste Project Context here]

I am writing src/eda.py. This file explores the data and saves charts and tables. It uses ONLY
rows from the train quarter, so nothing we learn can leak from validation or test.

Files already built:
- src/config.py: load_config(path="config.yaml") -> dict
- data/processed/labelled.parquet with columns: date, serial_number, model, failure, quarter,
  label_30d, location columns, is_legacy_format and SMART columns

Write these functions:

1. load_train(cfg) -> pd.DataFrame: loads labelled.parquet, keeps rows where model equals
   cfg["active_model"] and the quarter has role "train".

2. overview(df) -> dict with: rows, drives, failed_drives (drives with any label_30d = 1),
   positives, positive_rate, first_date, last_date, number of SMART columns, and the dtypes summary.

3. class_balance_over_time(df, path) -> None: weekly positive rate and weekly row count as a
   line chart saved to the given path.

4. missingness_report(df) -> pd.DataFrame: for each SMART column the null rate overall, among
   label_30d = 1 rows and among label_30d = 0 rows, and the difference. Add informative_missingness = True
   when the two null rates differ by more than 0.2. Save a bar chart of the 20 columns with the largest difference.

Important rules:
- Save every figure to reports/eda/ (create the folder), with axis labels, a title and a legend, then plt.close()
- Never modify the input DataFrame

Add clear comments. Only these functions. Nothing else.
```

## Prompt 12 — Distributions and Failing vs Healthy Drives

```text
Continue the same src/eda.py file.

Write these functions:

1. distribution_summary(df, cols, cfg) -> pd.DataFrame with, per column: min, median, p99, max,
   share of zeros, skewness, kurtosis, and heavy_tailed = True when the minimum is >= 0 and
   skewness > cfg["cleaning"]["skew_threshold"].

2. compare_failing_vs_healthy(df, key_cols, path) -> pd.DataFrame
   For each key attribute that exists in df (smart_5_raw, smart_9_raw, smart_187_raw, smart_188_raw,
   smart_194_raw, smart_197_raw, smart_198_raw) return the median and mean for label_30d = 1 rows
   against label_30d = 0 rows. Save box plots (log scale on the y axis for heavy-tailed columns)
   in one grid figure.

3. trend_before_failure(df, key_cols, path, window=60) -> None
   For drives that have any label_30d = 1 in the data, compute days_before_end = the drive's last
   date minus the row's date. Plot the mean of each key attribute against days_before_end for the
   last `window` days, with a dashed horizontal line for the mean of healthy drives and a vertical
   line at the 30-day horizon. One subplot per attribute.

Important rules:
- Only train rows. Explain in a comment why we look at days before the end of a failed drive's history
- Fully vectorised where possible

Add clear comments. Only these three functions. Nothing else.
```

## Prompt 13 — Relationships, Leakage Scan and Findings File

```text
Continue the same src/eda.py file.

Write these functions:

1. correlation_report(df, cols, threshold) -> pd.DataFrame of column pairs whose absolute Spearman
   correlation is >= threshold (use cfg["cleaning"]["corr_threshold"]). Also save a heatmap of the
   30 columns with the lowest null rates.

2. target_association(df, cols) -> pd.DataFrame: for each column the single-feature ROC-AUC and
   PR-AUC against label_30d (missing values filled with the column median). Save a bar chart of
   the top 20 by PR-AUC.

3. leakage_scan(df, cols) -> pd.DataFrame that flags a column when its single-feature ROC-AUC is
   above 0.98 or below 0.02, or when it is non-null almost only for label_30d = 1 rows. The flag
   text must say "suspected leakage: investigate before use".

4. group_analysis(df) -> dict of DataFrames: positive rate and row count by datacenter, by
   vault_id and pod_id (top 15 by row count, minimum 1000 rows), by is_legacy_format, and by drive
   age bucket (months since the drive first appears). Save each as CSV and a chart.

5. write_findings(cfg, results: dict) -> None that writes reports/eda/eda_findings.md with the
   sections: dataset overview, class imbalance, heavy-tailed columns, highly correlated pairs,
   informative missingness, top associated features, leakage flags, location observations, and a final section
   "Decisions for cleaning and feature engineering" with a bullet list generated from these results.

6. The main block:
if __name__ == "__main__":
- load the config and the train data, run every function above, save all figures and tables to reports/eda/
- print "EDA complete. Read reports/eda/eda_findings.md before building features"

Important rules:
- Only train rows. Never touch validation or test data
- Never modify the data. This file only reports

Add comments. Only these things.
```

**Run check:** open `reports/eda/eda_findings.md`. You should be able to answer: how imbalanced is the data, which attributes separate failing from healthy drives, which columns are heavy-tailed or duplicated, and whether any leakage flag needs to be explained or removed.

---

# FILE 6 — src/features.py

Purpose: build features from past data only, then a preprocessing pipeline that is fitted on train only.

## Prompt 14 — History Features

```text
[Paste Project Context here]

I am writing src/features.py.

Files already built:
- src/config.py: load_config(path="config.yaml") -> dict
- data/processed/labelled.parquet with columns: date, serial_number, model, capacity_bytes,
  failure, quarter, label_30d, location columns, is_legacy_format and SMART columns
- reports/eda/eda_findings.md (from src/eda.py): heavy-tailed columns, highly correlated pairs,
  informative missingness and leakage flags

Write a function add_history_features(df) -> pd.DataFrame for ONE drive model that adds:
1. For each of these attributes that exist in df (skip missing ones):
   smart_5_raw, smart_187_raw, smart_188_raw, smart_197_raw, smart_198_raw, smart_194_raw
   - <col>_diff7: value today minus the value 7 calendar days earlier for the same drive
   - <col>_diff14: same with 14 days
   Use a self-merge on (serial_number, date - N days). If that earlier row is missing, the result is NaN.
2. For smart_5_raw, smart_187_raw, smart_197_raw, smart_198_raw:
   - days_since_first_<col>: days since the first date the drive had a value > 0 (NaN if never)

Important rules:
- Use ONLY rows on or before the current date. Never look forward
- Fully vectorised
- Do not fill missing values here

Add clear comments. Only this function. Nothing else.
```

## Prompt 15 — Model Deviation, Age and Feature Table

```text
Continue the same src/features.py file.

1. Write add_context_features(df) -> pd.DataFrame that adds:
- <col>_dev_model: for the same key attributes, the drive's value minus the mean of all
  drives of the same model on the SAME date
- drive_age_days: days since the first date the drive appears in the data
- power_on_days: smart_9_raw / 24 if smart_9_raw exists

2. Write get_feature_columns(df, use_location=True) -> list[str] that returns every numeric
   feature column and EXCLUDES: serial_number, date, model, failure, quarter, label_30d, and
   capacity_bytes. If use_location is False also exclude datacenter, cluster_id, vault_id,
   pod_id, pod_slot_num. Location columns are returned as numeric codes only if present.

3. Write build_feature_table(df) -> pd.DataFrame that calls add_history_features and
   add_context_features in the right order and returns the table.

4. Write the main block:
if __name__ == "__main__":
- load the config and data/processed/labelled.parquet
- keep only rows where model == cfg["active_model"]
- call build_feature_table
- save to data/processed/features.parquet
- print the number of rows, the number of features and "Feature table saved"

Important rules: the deviation uses only same-date rows, so it never looks into the future.

Add comments. Only these things.
```

## Prompt 16 — Train-Only Cleaning Transformer

```text
Continue the same src/features.py file.

Write a class TrainOnlyCleaner(BaseEstimator, TransformerMixin) (scikit-learn compatible) with
__init__(self, corr_threshold=0.95, skew_threshold=2.0, clip_percentiles=(0.1, 99.9)),
fit(self, X, y=None), transform(self, X), get_feature_names_out() and to_dict().

fit learns ONLY from the DataFrame it receives (the train data) and stores the results in
attributes ending with an underscore:
1. constant columns (one unique value or fewer) to drop
2. one column from each highly correlated pair (absolute Spearman correlation >= corr_threshold)
   to drop: keep the column with fewer nulls, and prefer the raw column over the normalised one on a tie
3. clipping limits per remaining column at the clip_percentiles (winsorising outliers)
4. the columns with minimum >= 0 and skewness > skew_threshold, to which np.log1p is applied after clipping

transform applies exactly these learned rules. Missing values stay missing (imputation is the
next step). Raise a clear error if a learned column is missing.
to_dict() returns the learned rules so they can be saved to reports/cleaning_rules.json.

Important rules:
- Nothing is learned inside transform
- Add a comment explaining why this must be a pipeline step: cross-validation refits it on each
  training fold, so no information from the validation fold leaks into the rules

Add clear comments. Only this class. Nothing else.
```

## Prompt 17 — Preprocessing Pipeline and Leakage Test

```text
Continue the same src/features.py file.

1. Write build_preprocessor(feature_cols, scale, cfg) -> sklearn Pipeline with these steps in order:
- TrainOnlyCleaner, using the thresholds in cfg["cleaning"]
- median imputation that adds missing-value indicator columns (SimpleImputer with add_indicator=True)
- StandardScaler only if scale is True (for linear models)
- returns a Pipeline that is NOT yet fitted

2. Write tests/test_features.py using pytest:
- no-future-leakage test: take a small synthetic drive history, compute features, then delete
  all rows after day D and recompute. The feature values for day D must be identical.
- the imputer statistics, after fitting on a train DataFrame, equal the medians of the train
  data only, not of train plus validation
- the cleaner's dropped columns, clipping limits and log-transform list are computed from the train
  data only, and applying it to validation data does not change them

Add clear comments. Only these two things.
```

**Run check:** `pytest tests/test_features.py` passes. This test is the most important leakage guard in the project.

---

# FILE 7 — src/split.py

Purpose: train, validation and test by time, with a purge gap.

## Prompt 18 — Time-Based Splits with a Purge Gap

```text
[Paste Project Context here]

I am writing src/split.py.

Files already built:
- src/config.py: load_config(path="config.yaml") -> dict
- data/processed/features.parquet: one row per drive per day, with date, serial_number,
  quarter, label_30d and feature columns
- src/features.py: get_feature_columns(df, use_location=True) -> list[str]

Write a function assign_splits(df, cfg) -> dict[str, pd.DataFrame] with keys "train",
"validation", "test" that:
1. Uses the quarter roles in cfg["quarters"] to assign each row to a split
2. Applies a PURGE GAP: remove the last cfg["horizon_days"] days of the train period and of
   the validation period, because the labels of those rows use failures from the next period
3. Does NOT require that a drive appears in only one split. A drive seen in train is
   legitimately scored again later, as in real use. Instead, log how many drives appear in
   more than one split and explain this decision in a comment.
4. Logs for each split: rows, drives, failures, positive rate, first and last date

Important rules:
- Strictly time ordered: every date in train < every date in validation < every date in test
- Only rows, never labels, cross a boundary: do not move or relabel anything
- Add a comment explaining why the purge gap prevents label leakage

Add clear comments. Only this function. Nothing else.
```

## Prompt 19 — Checks, CV Folds and the Wrong Split

```text
Continue the same src/split.py file.

Write these functions:

1. check_splits(splits, cfg) -> None that raises AssertionError if:
- any date of an earlier split is not strictly earlier than every date of the later split
- the gap between the last train date and the first validation date is less than horizon_days
  (same for validation and test)

2. make_cv_folds(train_df, n_folds=4, horizon_days=30) -> list[tuple[np.ndarray, np.ndarray]]
- expanding-window time folds: split the train dates into n_folds+1 consecutive chunks;
  fold i trains on chunks up to i and validates on chunk i+1
- remove the last horizon_days days of each fold's training part (purge gap)
- return (train_index, validation_index) arrays

3. unseen_drive_subset(train_df, eval_df) -> pd.DataFrame that returns only the rows of eval_df
   whose serial_number never appears in train_df (a harder generalisation check)

4. random_split_wrong(df, test_size=0.2, seed=42) -> tuple[pd.DataFrame, pd.DataFrame]
   a deliberately WRONG random row-level split. Name it clearly and document in the docstring that
   it mixes days of the same drive across train and test and is used only to show how much it
   inflates the scores.

Then write tests/test_split.py (pytest): check_splits passes on valid splits and fails when a
validation row is moved into train; each CV fold's validation dates are later than its
training dates by at least horizon_days.

Add the main block: load config and features.parquet, call assign_splits and check_splits,
and print a table of rows, drives, failures and positive rate per split.

Add comments. Only these things.
```

**Run check:** `pytest tests/test_split.py` passes, and the printed split table shows validation and test with failures in them.

---

# FILE 8 — src/evaluate.py

Purpose: metrics and baselines, written before any model so the metric choice is made first.

## Prompt 20 — Metrics

```text
[Paste Project Context here]

I am writing src/evaluate.py.

Files already built:
- src/config.py: load_config(path="config.yaml") -> dict
- src/split.py: assign_splits(df, cfg) -> dict with "train", "validation", "test"

Write these functions using scikit-learn and NumPy:

1. confusion_values(y_true, y_score, threshold) -> dict with TN, FP, FN, TP
2. compute_metrics(y_true, y_score, threshold) -> dict with accuracy, precision, recall, f1,
   roc_auc, pr_auc (average precision), plus TN, FP, FN, TP. Handle division by zero by returning 0.0.
3. recall_at_top_k_per_day(df, score_col, label_col, k) -> float
   For each date take the k highest-scoring drives. Return the fraction of ALL positive rows
   that fall inside these daily top-k lists.
4. alerts_per_day(df, score_col, threshold) -> float: average number of rows above threshold per date

Important rules:
- Never use accuracy as the main metric (add a comment explaining why: failures are very rare)
- Every function takes plain arrays or DataFrames, no model objects

Add clear comments. Only these functions. Nothing else.
```

## Prompt 21 — Plots

```text
Continue the same src/evaluate.py file.

Using Matplotlib, write functions that SAVE figures to reports/figures/ (create the folder
if missing) and close each figure after saving (plt.close()):

1. plot_confusion_matrix(y_true, y_score, threshold, path) - heatmap with counts, title "Confusion Matrix"
2. plot_roc(y_true, y_score, path) - title "ROC Curve", show the AUC in the legend
3. plot_pr(y_true, y_score, path) - title "Precision-Recall Curve", show the PR-AUC in the legend,
   draw the positive rate as a dashed baseline
4. plot_threshold_curves(y_true, y_score, path) - precision, recall and F1 against threshold in one chart

Every chart needs axis labels, a title and a legend.

Add clear comments. Only these functions. Nothing else.
```

## Prompt 22 — Baselines and Main Block

```text
Continue the same src/evaluate.py file.

1. Write never_fails_baseline(df) -> np.ndarray that predicts 0 for every row.
2. Write rule_baseline(df) -> np.ndarray that predicts 1 when smart_5_raw > 0 or
   smart_197_raw > 0 (use only the columns that exist).

3. Write the main block at the bottom:
if __name__ == "__main__":
- load the config and features.parquet, call assign_splits
- evaluate both baselines on the VALIDATION split with compute_metrics (use the 0/1 predictions as scores, threshold 0.5)
- also report recall_at_top_k_per_day for the rule baseline using cfg["alert_budget_k"]
- save a comparison table to reports/baselines.csv
- print the table and one sentence: "Never-fails baseline has accuracy X% but catches 0 failures"

Important rule: do not touch the test split here.

Add comments. Only these things.
```

**Run check:** the "never fails" baseline shows accuracy above 99% and recall 0. This is the accuracy trap, and it motivates the metric choice.

---

# FILE 9 — src/train.py

Purpose: compare algorithms, imbalance strategies and regularisation, with leak-free pipelines.

## Prompt 23 — Models and Imbalance Pipelines

```text
[Paste Project Context here]

I am writing src/train.py.

Files already built:
- src/config.py: load_config(path="config.yaml") -> dict
- src/features.py: get_feature_columns(df, use_location=True), build_preprocessor(feature_cols, scale, cfg)
- src/split.py: assign_splits(df, cfg) -> dict with "train", "validation", "test"
- src/evaluate.py: compute_metrics(y_true, y_score, threshold), recall_at_top_k_per_day(...)

Write a function get_model(name, params=None) -> estimator that returns:
- "lr_l1": LogisticRegression(penalty="l1", solver="saga")
- "lr_l2": LogisticRegression(penalty="l2")
- "rf": RandomForestClassifier
- "xgb": XGBClassifier
Use seed 42 everywhere and accept a params dictionary that overrides the defaults.

Then write build_pipeline(model_name, strategy, feature_cols, params=None) ->
imblearn.pipeline.Pipeline for strategy in:
- "none": preprocessor then model
- "class_weight": same, with class_weight="balanced" (or scale_pos_weight for XGBoost)
- "smote": preprocessor then SMOTE then model
- "undersample": preprocessor then RandomUnderSampler(sampling_strategy=0.1) then model
The preprocessor scales only for the logistic models.

Important rules:
- Use the imblearn Pipeline so resampling happens ONLY inside fit and never touches validation data
- If SMOTE is slow, apply it to a random sample of at most 500000 training rows (add a comment)

Add clear comments. Only these two functions. Nothing else.
```

## Prompt 24 — Model Comparison with MLflow

```text
Continue the same src/train.py file.

Write a function run_comparison(cfg) -> pd.DataFrame that:
1. Loads data/processed/features.parquet, keeps rows of cfg["active_model"], calls assign_splits
2. Gets feature columns with get_feature_columns
3. For each model in [lr_l1, lr_l2, rf, xgb] and each strategy in [none, class_weight, smote, undersample]:
   - fits the pipeline on TRAIN only
   - scores TRAIN and VALIDATION with predict_proba
   - computes compute_metrics at threshold 0.5, pr_auc, and recall_at_top_k_per_day on
     VALIDATION with k = cfg["alert_budget_k"]
   - records the train PR-AUC minus the validation PR-AUC as overfit_gap
   - logs parameters, metrics and the model to MLflow (local ./mlruns), one run per combination
4. Returns a table with one row per combination, sorted by validation PR-AUC
5. Saves it to reports/model_comparison.csv

Important rules:
- The test split is never loaded into a model or scored here
- If one combination fails, log the error and continue with the next
- Make a progress log line for each combination

Add clear comments. Only this function. Nothing else.
```

## Prompt 25 — Regularisation Study and Main Block

```text
Continue the same src/train.py file.

1. Write regularisation_study(cfg) -> pd.DataFrame that:
- fits lr_l1 and lr_l2 with class_weight on TRAIN for C in np.logspace(-4, 2, 7)
- records validation PR-AUC for each C and the number of non-zero coefficients (L1)
- saves reports/figures/regularisation_c_vs_prauc.png (log x axis, one line per penalty, labelled axes, title, legend)
- for the best L1 setting, saves the list of features with non-zero coefficients, ranked by absolute value,
  to reports/l1_selected_features.csv
- also records, for the random forest and XGBoost, train PR-AUC and validation PR-AUC at three
  max_depth values (3, 6, 12), saved to reports/tree_depth_gap.csv

2. Write the main block:
if __name__ == "__main__":
- load the config
- run run_comparison and regularisation_study
- print the top 5 rows of the comparison and "Training complete. See reports/ and MLflow"

Add comments. Only these two things.
```

**Run check:** open `reports/model_comparison.csv` and look at recall, precision, PR-AUC and `overfit_gap`. Start MLflow with `mlflow ui`.

---

# FILE 10 — src/tune.py

## Prompt 26 — Hyperparameter Tuning with Time-Aware CV

```text
[Paste Project Context here]

I am writing src/tune.py.

Files already built:
- src/config.py: load_config(path="config.yaml") -> dict
- src/features.py: get_feature_columns(df, use_location=True)
- src/split.py: assign_splits(df, cfg), make_cv_folds(train_df, n_folds=4, horizon_days=30)
- src/evaluate.py: compute_metrics(...), recall_at_top_k_per_day(...)
- src/train.py: build_pipeline(model_name, strategy, feature_cols, params=None)
- reports/model_comparison.csv with columns model, strategy and validation metrics

Write a function tune_best(cfg, n_iter=20) -> dict that:
1. Reads reports/model_comparison.csv and takes the best combination by validation PR-AUC
2. Defines a sensible parameter search space for that model (for XGBoost: max_depth, learning_rate,
   n_estimators, subsample, colsample_bytree; for Random Forest: max_depth, min_samples_leaf,
   n_estimators; for logistic regression: C)
3. Runs a random search of n_iter candidates. Score each candidate with the time-aware folds
   from make_cv_folds on the TRAIN split only, using PR-AUC. Report the mean and standard
   deviation across folds and flag candidates with a high standard deviation as unstable
4. Refits the best candidate on the full TRAIN split and evaluates it ONCE on VALIDATION
5. Prints train PR-AUC, mean CV PR-AUC and validation PR-AUC side by side
6. Logs all trials to MLflow
7. Saves the fitted pipeline and settings to models/model_bundle.joblib as a dictionary with keys
   "pipeline", "feature_cols", "active_model", "model_name", "strategy", "params", "threshold" (None for now)
8. Returns a dictionary with the best params and scores

Important rules:
- Neither the validation nor the test split is used for choosing parameters
- Add the main block: load config, run tune_best, print the result

Add clear comments. Only this function and the main block. Nothing else.
```

---

# FILE 11 — src/threshold.py

Purpose: turn scores into decisions using cost, then evaluate the test set once.

## Prompt 27 — Cost-Based Threshold

```text
[Paste Project Context here]

I am writing src/threshold.py.

Files already built:
- src/config.py: load_config(path="config.yaml") -> dict  (cost_missed_failure, cost_false_alarm, alert_budget_k)
- src/split.py: assign_splits(df, cfg)
- src/evaluate.py: confusion_values(...), compute_metrics(...), alerts_per_day(...), plot_threshold_curves(...)
- models/model_bundle.joblib: dictionary with "pipeline", "feature_cols", "threshold" (None)

Write a function choose_threshold(y_true, y_score, dates, cfg) -> dict that:
1. Sweeps 200 thresholds between 0 and 1 (or the unique score quantiles)
2. At each threshold computes the confusion values, precision, recall and
   total_cost = FN * cost_missed_failure + FP * cost_false_alarm
3. Applies the alert-budget constraint: average alerts per day <= cfg["alert_budget_k"]
4. Chooses the threshold with the lowest total cost among those that satisfy the constraint
5. Returns threshold, total_cost, precision, recall, alerts_per_day, and the full sweep table

Then write a function freeze_threshold(cfg) -> None that:
- loads the bundle, scores the VALIDATION split only
- calls choose_threshold, saves reports/threshold.json and updates "threshold" in the bundle
- saves the validation scores (serial_number, date, label_30d, score) to reports/validation_scores.parquet
- saves a cost-vs-threshold chart and the precision/recall chart to reports/figures/

Important rules:
- NO test data is used to pick the threshold
- Explain in a comment why accuracy is not used for this decision

Add clear comments. Only these two functions. Nothing else.
```

## Prompt 28 — Final Test Evaluation (Runs Once)

```text
Continue the same src/threshold.py file.

Write a function final_test(cfg, force=False) -> dict that:
1. Raises a clear error if reports/test_results.json already exists and force is False
   ("The test set was already evaluated. Use --force only if you accept the risk of overfitting to the test set.")
2. Loads the bundle with its frozen threshold and scores the TEST split exactly once
3. Computes the confusion matrix, precision, recall, F1, ROC-AUC, PR-AUC, recall at top-k and total cost
4. Also fits the same model on a deliberately wrong random row-level split (random_split_wrong)
   and reports its PR-AUC, to show how much leakage would have inflated the score
5. Saves everything to reports/test_results.json, including the gap between validation and test performance
6. Saves confusion matrix, ROC and PR figures for the test set

Write the main block with argparse: --step freeze | test, and --force.

Add tests/test_threshold.py: the threshold is the same when test data is changed, and the guard
blocks a second run.

Add comments. Only these things.
```

**Run check:** `python -m src.threshold --step freeze`, look at the cost curve, then run `--step test` once.

---

# FILE 12 — src/ablation.py

## Prompt 29 — Location-Feature Ablation

```text
[Paste Project Context here]

I am writing src/ablation.py.

Files already built:
- src/config.py: load_config(path="config.yaml")
- src/features.py: get_feature_columns(df, use_location=True)
- src/split.py: assign_splits(df, cfg), unseen_drive_subset(train_df, eval_df)
- src/train.py: build_pipeline(...)
- src/evaluate.py: compute_metrics(...), recall_at_top_k_per_day(...)
- models/model_bundle.joblib with "model_name", "strategy", "params"

Write run_ablation(cfg) -> pd.DataFrame that trains the best model configuration with the same
seed on TRAIN and evaluates on VALIDATION for these experiments:
A. all features including location columns
B. without datacenter, cluster_id, vault_id, pod_id, pod_slot_num
C. without those columns and without is_legacy_format
D. experiment A and B evaluated only on validation rows of drives never seen in training
   (unseen_drive_subset), and a second version evaluated only on vault_ids never seen in training

For each experiment report PR-AUC, recall at top-k and precision and recall at the frozen threshold.
Add permutation importance on VALIDATION for experiment A (top 15 features) and save to
reports/ablation_importance.csv. Save the results to reports/ablation_results.csv, log to MLflow,
and print a short written conclusion: do location features help, hurt, or act as a proxy?

Important rule: this analysis informs the feature decision. It must never use the test split.

Add the main block and clear comments. Only this. Nothing else.
```

---

# FILE 13 — src/score.py

## Prompt 30 — Reusable Scoring Function

```text
[Paste Project Context here]

I am writing src/score.py (batch scoring).

Files already built:
- src/config.py: load_config(path="config.yaml")
- src/features.py: build_feature_table(df) -> pd.DataFrame, get_feature_columns(df, use_location=True)
- models/model_bundle.joblib: dictionary with "pipeline", "feature_cols", "threshold", "active_model"

Write these functions:

1. load_bundle(cfg) -> dict that loads models/model_bundle.joblib and raises a clear error if
   the threshold is None ("Run the threshold step first").

2. score_snapshots(feature_df, bundle) -> pd.DataFrame that:
- checks that all bundle["feature_cols"] exist in feature_df and raises a clear error otherwise
- scores with pipeline.predict_proba
- returns serial_number, date, model, risk_score, flagged (risk_score >= threshold)

3. top_contributors(pipeline, feature_df_row, n=3) -> list[str] that returns the n features
   contributing most to the score for one row (use SHAP for tree models, coefficient times
   scaled value for logistic regression).

Important rule: this is the ONLY place where scoring logic exists. The API will import these
functions, so they must not print or read files other than in load_bundle.

Add clear comments. Only these three functions. Nothing else.
```

## Prompt 31 — Daily Replacement List

```text
Continue the same src/score.py file.

1. Write build_daily_list(snapshots_df, cfg) -> pd.DataFrame that:
- validates that the required columns exist and the drive model equals active_model
- calls build_feature_table on the snapshots (they must contain at least 15 days of history per drive)
- keeps the latest date per drive, calls score_snapshots
- sorts by risk_score descending and keeps the top cfg["alert_budget_k"] rows
- adds serial_number, model, vault_id, pod_id, pod_slot_num, risk_score and the top 3 contributors

2. Write the main block with argparse: --input (folder or Parquet of recent snapshots) and --date
   - saves reports/daily_replacement_list_<date>.csv
   - prints the number of drives scored, the number flagged, the runtime and "Scoring complete"

Write tests/test_score.py: on a small synthetic snapshot the output has K rows, is sorted by
risk score descending, and contains the expected columns.

Add comments. Only these things.
```

---

# FILE 14 — src/monitor.py

## Prompt 32 — Drift and Status

```text
[Paste Project Context here]

I am writing src/monitor.py.

Files already built:
- src/config.py: load_config(path="config.yaml")  (psi_threshold = 0.2)
- src/features.py: get_feature_columns(df, use_location=True)
- data/processed/features.parquet, models/model_bundle.joblib

Write these functions:

1. psi(reference, current, bins=10) -> float: Population Stability Index with bin edges taken from
   the reference quantiles; handle empty bins with a small epsilon.
2. feature_drift(reference_df, current_df, feature_cols) -> pd.DataFrame with feature, psi and a flag psi > cfg["psi_threshold"]
3. weekly_summary(scored_df) -> pd.DataFrame with weekly mean predicted probability and alert rate;
   when label_30d is present also weekly precision and recall
4. drift_status(drift_table, weekly_df) -> tuple[str, str] returning ("stable" | "warning" | "retrain", reason)
   Document the rules in a docstring: "retrain" if at least 3 key features exceed PSI 0.2 or weekly
   recall drops by more than 30% relative to validation; "warning" if any feature exceeds the PSI threshold.

Write the main block: reference = train rows, current = rows from the quarter with role "drift"
(or a message if none); score them with the bundle; save reports/monitoring_report.csv,
reports/figures/psi_by_feature.png and a note reports/rollout_plan.md describing shadow mode,
canary rollout and rollback in plain language. Print the status and reason.

Write tests/test_monitor.py: PSI is about 0 for identical data and large for a clearly shifted
distribution; drift_status returns the right state for synthetic cases.

Add clear comments. Only these things.
```

---

# FILE 15 — app/api/main.py (FastAPI)

## Prompt 33 — Setup and Loading

```text
[Paste Project Context here]

I am building a FastAPI REST API for this system, in app/api/main.py, app/api/schemas.py and app/api/service.py.

Files already built:
- src/config.py: load_config(path="config.yaml")
- src/score.py: load_bundle(cfg), score_snapshots(feature_df, bundle), top_contributors(...)
- src/features.py: build_feature_table(df)
- reports/: daily_replacement_list_<date>.csv, validation_scores.parquet, test_results.json,
  threshold.json, monitoring_report.csv
- data/processed/features.parquet

Write the initial setup:
1. Import all necessary libraries (FastAPI, Pydantic, pandas, uvicorn)
2. Create the FastAPI app with:
   - title: "Hard-Drive Failure Early-Warning API"
   - description: "API for scoring drives and reading monitoring results"
   - version: "1.0.0"
3. In service.py write a class ModelService that loads the config and the model bundle ONCE at
   startup (use FastAPI's lifespan handler) and exposes helper methods for reading report files.
4. Enable CORS for localhost only.
5. Add a middleware that logs every request with its latency.

Add clear comments. Only this setup. Nothing else yet.
```

## Prompt 34 — GET Endpoints

```text
Continue the same API.

Write these 6 GET endpoints:

1. GET /health: status "ok" and model_loaded true or false
2. GET /model-info: model name, selected drive model, training, validation and test periods,
   threshold, horizon_days
3. GET /replacement-list?date=YYYY-MM-DD&top_k=: reads reports/daily_replacement_list_<date>.csv
   (latest file if date is omitted), limited to top_k rows. Return 404 with a clear message if no file exists.
4. GET /drives/{serial_number}/history?days=30: the key SMART values (smart_5_raw, smart_187_raw,
   smart_197_raw, smart_198_raw, smart_194_raw) over the last N days for that drive from the
   processed data. Return 404 if the drive is unknown.
5. GET /performance: validation metrics and, only if reports/test_results.json exists, the test metrics
6. GET /drift-status: status, reason and PSI table from reports/monitoring_report.csv

Define a Pydantic response model for each endpoint in schemas.py.
Return a consistent JSON error format for every error.

Add clear comments on each endpoint. Only these 6 endpoints. Nothing else.
```

## Prompt 35 — POST /score with Pydantic and Run Block

```text
Continue the same API.

1. In schemas.py write Pydantic models:
- Snapshot: date (YYYY-MM-DD string), plus the SMART columns as optional floats
- ScoreRequest: serial_number (string), model (string), snapshots (list of Snapshot, at least 15 items)
  with validators that reject unsorted dates, duplicate dates, a drive model different from the
  active model, and fewer than 15 snapshots, each with a clear error message
- ScoreResponse: serial_number, date, risk_score, flagged, threshold, top_contributors (list of 3 strings)

2. Write POST /score that converts the snapshots to a DataFrame, calls build_feature_table, takes
   the latest row, calls score_snapshots and top_contributors from src/score.py, and returns ScoreResponse.
   Do NOT reimplement any feature or scoring logic inside the API.

3. Add the run block at the bottom:
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.api.main:app", host="0.0.0.0", port=8000, reload=True)
and a root endpoint GET / returning message, docs link and version.

4. Write tests/test_api.py with FastAPI TestClient: /health works; a payload with 5 snapshots
   returns 422; an unknown drive on /history returns 404; POST /score returns the SAME risk_score
   as src/score.py gives for the same drive.

Add clear comments. Only these things.
```

**Run check:** `uvicorn app.api.main:app --reload`, open `/docs`, and test every endpoint. `pytest tests/test_api.py` passes.

---

# FILE 16 — app/ui (Streamlit)

## Prompt 36 — Page Setup and Replacement List

```text
[Paste Project Context here]

I am building a Streamlit dashboard called "Hard-Drive Failure Early-Warning System"
in app/ui/streamlit_app.py with pages in app/ui/pages/.

Files already built (the dashboard reads data ONLY through this API, using httpx):
- GET /health, GET /model-info
- GET /replacement-list?date=&top_k=
- GET /drives/{serial_number}/history?days=
- GET /performance, GET /drift-status
- config.yaml has api_url

Write the initial setup in streamlit_app.py:
1. Import streamlit, httpx, pandas, plotly.express
2. Page config: title "Hard-Drive Failure Early-Warning System", layout "wide", page_icon "💽"
3. Write a small api_client module (app/ui/api_client.py) with a get(path, params) function that
   uses st.cache_data with a 60-second TTL and returns a friendly error object instead of raising
4. If /health fails show a clear message "API is not running. Start it with: uvicorn app.api.main:app" and a Retry button, then stop
5. Show the title and 4 KPI cards in ONE row using st.columns(4): drives flagged today,
   threshold, model name, training period (from /model-info)

Then write pages/1_Replacement_List.py:
- date picker and a top-K slider
- table with serial_number, model, vault, pod, slot, risk score, top contributors
- rows with risk above the threshold highlighted
- a download button for the CSV

Add clear comments. Only this. Nothing else yet.
```

## Prompt 37 — Drive Detail and Model Performance

```text
Continue the same Streamlit app.

Write pages/2_Drive_Detail.py:
- a selectbox of drives from the latest replacement list, plus a text box for a serial number
- Plotly line charts of the key SMART attributes over the last 30 days (from /history)
- the drive's risk score and its top 3 contributing features

Write pages/3_Model_Performance.py:
- validation metrics and, if available, test metrics, clearly labelled "Final - not adjustable"
- confusion matrix and precision-recall curve for the validation scores
- a what-if slider for the threshold, applied to the VALIDATION scores only (from /performance),
  showing the confusion matrix, precision, recall, F1 and total cost using the cost values
  from the API. The calculation must match src/evaluate.py's compute_metrics on the same inputs
- a one-line plain-language caption under each metric

All charts need titles, axis labels and legends. No business logic in the UI beyond the what-if calculation.

Add clear comments. Only these two pages. Nothing else.
```

## Prompt 38 — Drift Page and Tests

```text
Continue the same Streamlit app.

Write pages/4_Drift_Monitor.py:
- the status (stable / warning / retrain) as a coloured banner with the reason
- a bar chart of PSI per feature with a horizontal line at the PSI threshold
- the weekly alert rate and mean predicted probability as line charts
- a short explanation of what PSI means in plain language

Write tests/test_ui_helpers.py with pytest and mocked API responses:
- the api_client returns a friendly error object when the API is down
- the what-if threshold calculation equals compute_metrics from src/evaluate.py on the same inputs

Run command: streamlit run app/ui/streamlit_app.py

Add clear comments. Only these things.
```

**Run check:** start the API, then the dashboard, and click through all four pages. Stop the API and confirm the friendly message appears.

---

# FILE 17 — genai_chatbot/ (optional, Gen AI extension using the Gemini API)

Purpose: a second, separate conversational assistant that answers free-form questions using
Google's Gemini API with function-calling, falling back to the classic chatbot (FILE 16-style)
if Gemini is unavailable. Requires its own virtual environment, for the same reason as the
classic chatbot's — TensorFlow is needed for the fallback path.

## Prompt 39 — Settings and Tool Functions

```text
I am building genai_chatbot/, a Gemini-powered chatbot that sits alongside (not replacing)
an existing rule-based chatbot/ folder with: chatbot/api_client.py (get/post + ApiError),
chatbot/nlu.py (predict_intent), chatbot/entities.py (extract_entities),
chatbot/dialogue_manager.py (handle), chatbot/responses.py (render).

The main FastAPI service exposes these read-only GET endpoints: /replacement-list
(top_k, date), /model-info, /drives/{serial_number}/history (days), /drift-status,
/performance.

Write genai_chatbot/settings.py that loads a genai_chatbot/.env file with python-dotenv
(soft-fail if not installed) and exposes: GEMINI_API_KEY, GEMINI_MODEL (default
"gemini-flash-latest" — use a "-latest" alias, not a pinned version, since pinned model
versions get deprecated for new API keys without warning), the main API's base URL, this
app's own API URL, and a MAX_TOOL_ROUNDS cap.

Write genai_chatbot/tools.py with one Python function per main-API endpoint above, each
with type hints and a docstring (the Gemini SDK builds its function-calling schema from
these automatically). Each function must validate/clamp its arguments BEFORE calling the
API — treat arguments proposed by the model as untrusted input (clamp top_k to [1, 1000],
regex-validate serial_number as 6-20 alphanumeric characters, reject non-ISO dates). Reuse
chatbot/api_client.py for the HTTP calls; return {"error": message} instead of raising.

Add clear comments. Only these two files.
```

## Prompt 40 — Manual Function-Calling Chat Engine

```text
Continue genai_chatbot/.

Write genai_chatbot/gemini_client.py using the google-genai SDK (`from google import genai`,
`from google.genai import types`). Implement MANUAL function-calling (not automatic):

- `get_client()` builds `genai.Client(api_key=...)`, raising a custom
  GeminiUnavailableError if the key is missing.
- `run_chat_turn(history, user_message)` sends the conversation plus
  `config=types.GenerateContentConfig(tools=tools.ALL_TOOLS,
  automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))`, then loops
  while `response.function_calls` is non-empty (cap at MAX_TOOL_ROUNDS): execute each tool by
  name, append the model's turn, then append a new turn with
  `types.Content(role="user", parts=[types.Part.from_function_response(name=.., response=..)])`
  for EACH tool result — the Gemini API has no "tool" role (unlike OpenAI's function role),
  function responses must go back with role="user". Build a citation string per tool call
  (name + args) instead of trusting the model to report its own sources. Wrap any exception
  from the SDK in GeminiUnavailableError.
- `turns_to_contents`/`contents_to_turns` convert between plain {role, text} dicts (for a
  JSON API request/response) and the SDK's Content objects, dropping intermediate
  function-call/function-response parts when collapsing back to plain turns.

Add clear comments. Only this file.
```

## Prompt 41 — True Fallback to the Legacy Classifier

```text
Continue genai_chatbot/.

Write genai_chatbot/fallback.py. When Gemini is unavailable, this must actually run the
EXISTING trained classifier pipeline from chatbot/ (nlu.predict_intent -> entities.
extract_entities -> dialogue_manager.handle -> responses.render), not just return an error
message. Always return an envelope {"answer":, "citations":, "source": "fallback"} where
citations clearly states the answer came from the legacy TensorFlow classifier because
Gemini was unavailable, naming the classifier variant used. If chatbot/'s models were never
trained (nlu.artifacts_available() is False), return a clear message instead of raising.

Add clear comments. Only this file.
```

## Prompt 42 — Dashboard Narration (No Tool-Calling)

```text
Continue genai_chatbot/.

Write genai_chatbot/narrate.py with one function narrate(kind, data) -> (text, source)
for kind in {"feature-importance", "drift", "performance"}. This is a SINGLE-TURN prompt
with NO tools - the caller (the main Streamlit dashboard) already has the data; Gemini's
job is only to phrase it in plain English in 2-3 sentences, never to invent a number that
isn't in `data`. On any Gemini failure, fall back to a plain deterministic template string
(not the TensorFlow model - this isn't an intent-classification problem) and return
source="fallback_template".

Add clear comments. Only this file.
```

## Prompt 43 — Own FastAPI Service and Streamlit Chat UI

```text
Continue genai_chatbot/.

Write genai_chatbot/api.py (FastAPI, run with `uvicorn genai_chatbot.api:app --port 8600`):
- POST /chat: body {message, history: [{role, text}]} -> {answer, citations, source,
  history}. Calls gemini_client.run_chat_turn; on GeminiUnavailableError, calls
  fallback.answer(message) instead and still returns a 200 with source="fallback".
- POST /narrate/feature-importance, /narrate/drift, /narrate/performance: body {data: {...}}
  -> {narrative, source}, calling narrate.narrate(kind, data).

Write genai_chatbot/streamlit_app.py (run with
`streamlit run genai_chatbot/streamlit_app.py --server.port 8503`): a chat UI with a text
input for the Gen AI API URL, conversation history kept in st.session_state and replayed to
POST /chat each turn, citations shown under every reply, and a visible warning banner when
a reply's source is "fallback".

Add clear comments. Only these two files.
```

## Prompt 44 — Tests and Dashboard Integration

```text
Continue the project.

Write pytest tests, one file per concern, using monkeypatch/mocking (never calling the real
Gemini API or a live main API in tests):
- tests/test_genai_tools.py: argument clamping/validation and correct endpoint mapping
  (mock chatbot.api_client.get) - must run without tensorflow or google-genai installed.
- tests/test_genai_fallback.py: skip cleanly if tensorflow/nltk or trained chatbot models are
  missing (pytest.importorskip, same pattern as tests/test_chatbot_nlu.py); otherwise assert
  the fallback citation is always present.
- tests/test_genai_narrate.py: skip cleanly if google-genai isn't installed
  (pytest.importorskip("google.genai")); mock the Gemini client to test both the success and
  fallback-template paths.

Then add a get_narrative(kind, data) helper to app/ui/api_client.py (same ApiError pattern
as the existing get/post helpers) and a button-gated "Explain/Summarize with AI" expander to
app/ui/pages/2_Drive_Detail.py, 3_Model_Performance.py and 4_Drift_Monitor.py, each calling
one of the three narrate endpoints. Do not call these automatically on page load - gate them
behind a button so a page view never triggers a Gemini API call by itself.

Add clear comments. Only these things.
```

**Run check:** `python -m venv genai_chatbot\.venv`, install `genai_chatbot\requirements.txt`
(same TensorFlow/Streamlit pins as `chatbot/requirements.txt` plus `google-genai`,
`python-dotenv`, `fastapi`, `uvicorn`), copy `genai_chatbot\.env.example` to `.env` and set a
real `GEMINI_API_KEY`, then start the main API, `genai_chatbot.api:app` (port 8600) and
`genai_chatbot/streamlit_app.py` (port 8503). Ask "how many drives are at risk?" and confirm
the reply cites a tool call like `get_replacement_list(top_k=...)`. Stop/unset the API key,
ask again, and confirm the reply now shows the legacy-classifier fallback citation instead.

---

# After Each File is Complete — Test Prompt

Use this in a **different** AI tool after each file:

```text
Here is my [filename] code and its tests:

[paste your code]

Review this code for:
1. Are all business rules correct?
   (HDD and SSD never pooled, date parsed as %Y-%m-%d, label looks 30 days ahead only,
   test set used once, threshold chosen on validation only)
2. Any data leakage? (features using future data, anything fitted on validation or test data,
   resampling applied outside the training pipeline, the purge gap missing)
3. Any bugs or edge cases missed? (missing history for a drive, drives that stop reporting,
   empty splits, schema differences between quarters, divide by zero in metrics)
4. Any missing comments, type hints or tests?
5. Anything that would cause an error or a memory problem when run on the real 45 GB data?

List findings as blocker / major / minor with the exact fix. Do not rewrite the whole file.
```

---

*Data source: Backblaze Drive Stats (backblaze.com/drivestats). Cite Backblaze in all outputs.*