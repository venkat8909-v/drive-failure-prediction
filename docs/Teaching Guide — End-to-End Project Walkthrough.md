# Teaching Guide — End-to-End Walkthrough
### Hard-Drive Failure Early-Warning System

This document explains the **entire project**, in order, using the actual numbers your
pipeline produced (not generic textbook examples). Read it top to bottom once yourself;
then you can teach each section as a standalone 10–20 minute block.

---

## 0. The one-sentence version

> Every day, for every hard drive in a data centre, predict "will this drive fail in the
> next 30 days?" using its health sensors (SMART attributes), and hand engineers a short,
> ranked list of the riskiest drives so they can swap them **before** they fail.

```mermaid
flowchart LR
    A[Raw CSVs\nBackblaze] --> B[profile.py\nchoose drive model]
    B --> C[ingest.py\nraw -> Parquet]
    C --> D[labels.py\nadd 30-day label]
    D --> E[eda.py\nunderstand train data]
    E --> F[features.py\nengineer features]
    F --> G[split.py\ntime-based splits]
    G --> H[evaluate.py\nbaselines]
    H --> I[train.py\n4 algos x 4 imbalance strategies]
    I --> J[tune.py\nhyperparameter search]
    J --> K[threshold.py\nfreeze threshold, test once]
    K --> L[ablation.py / monitor.py\nlocation study, drift]
    K --> M[score.py\nnightly batch list]
    M --> N[FastAPI]
    N --> O[Streamlit dashboard]
```

Everything below explains one box in that diagram at a time.

---

## 0.1 End-to-end ML pipeline architecture (Business Requirement → Monitoring)

You asked for the standard **BR → Data → Analysis → Preprocessing → Feature Engineering →
Model Training → Model Evaluation → Model Monitoring** lifecycle. That's the right skeleton,
but a real, leak-free ML project needs a few stages this list leaves implicit — **labelling**,
**time-based splitting**, **imbalance/regularisation handling**, **threshold selection**, and
**deployment/serving** all sit between "preprocessing" and "monitoring." The diagram below is
the complete picture, with every stage mapped to the exact file(s) that implement it:

```mermaid
flowchart TD
    BR["BUSINESS REQUIREMENT\nPredict 30-day drive failure.\nFN=₹50,000, FP=₹2,000"]
    BR -. defines .-> CFG["config.yaml\n(quarters, costs, seed, paths)"]

    subgraph S1["1. DATA"]
        D1["Raw Backblaze CSVs\ndata/raw/data_Q*_20XX/*.csv"]
        D2["src/profile.py\nDuckDB: null-rates, failure counts\n-> choose drive model"]
        D3["src/ingest.py\nfilter model + sample healthy drives\n-> data/processed/*.parquet"]
        D4["src/labels.py\nadd label_30d\n-> data/processed/labelled.parquet"]
        D1 --> D2 --> D3 --> D4
    end

    subgraph S2["2. ANALYSIS (train period only)"]
        E1["src/eda.py\nclass balance, skew, correlation,\nleakage scan, single-feature PR-AUC\n-> reports/eda/eda_findings.md"]
    end

    subgraph S3["3. PREPROCESSING + FEATURE ENGINEERING"]
        F1["src/features.py\nrolling 7/14-day diffs, days-since-nonzero,\npeer deviation, drive age\n-> data/processed/features.parquet"]
        F2["TrainOnlyCleaner (inside the pipeline)\ndrop constant/correlated cols,\nclip outliers, log-transform\n(fit on TRAIN fold only, every time)"]
        F1 --> F2
    end

    subgraph S4["4. SPLITTING (time-based, not random)"]
        SP1["src/split.py\nassign_splits(): by quarter role\n+ purge gap of horizon_days\ncheck_splits(): asserts no boundary leak"]
        SP2["make_cv_folds(): expanding-window\nCV folds inside TRAIN only, purge-gapped"]
        SP1 --> SP2
    end

    subgraph S5["5. MODEL TRAINING"]
        T0["src/evaluate.py\nbaselines: never-fails, SMART-rule\n-> reports/baselines.csv (accuracy trap)"]
        T1["src/train.py\n4 algorithms x 4 imbalance strategies\n-> reports/model_comparison.csv + MLflow"]
        T2["src/tune.py\nrandom search + time-aware CV\non the WINNING algorithm\n-> models/model_bundle.joblib"]
        T0 --> T1 --> T2
    end

    subgraph S6["6. MODEL EVALUATION"]
        V1["src/threshold.py --step freeze\ncost-based threshold search on VALIDATION\n-> reports/threshold.json"]
        V2["src/threshold.py --step test\nscore TEST once, frozen threshold\n+ leakage demo (wrong random split)\n-> reports/test_results.json"]
        V3["src/ablation.py\nlocation-feature ablation\n-> reports/ablation_results.csv"]
        V1 --> V2
        V1 --> V3
    end

    subgraph S7["7. DEPLOYMENT / SERVING"]
        SC1["src/score.py\nnightly batch scoring\n-> reports/daily_replacement_list_*.csv"]
        API["app/api/ (FastAPI)\nloads model_bundle.joblib once\nreuses src/features.py + src/score.py"]
        UI["app/ui/ (Streamlit)\n4 dashboard pages, calls API only"]
        SC1 --> API --> UI
    end

    subgraph S8["8. MODEL MONITORING"]
        M1["src/monitor.py\nPSI per feature vs train,\nweekly recall/precision,\ndrift_status: stable/warning/retrain\n-> reports/drift_status.json"]
        M2["reports/rollout_plan.md\nshadow -> canary -> full rollout -> rollback"]
        M1 --> M2
    end

    CFG --> D1
    D4 --> E1
    E1 -. cleaning rules .-> F1
    F2 --> SP1
    SP2 --> T0
    T2 --> V1
    V2 --> SC1
    V1 --> SC1
    SC1 -.-> M1
    M2 -. retrain trigger .-> T1
```

### Step-by-step: what runs, on what data, producing what

| # | Stage | Files used (input → script → output) | What actually happens | Train / Val / Test? |
|---|---|---|---|---|
| 0 | **Business requirement** | `docs/PRD — ...md`, `config.yaml` | Define the prediction target (30-day failure), the cost model (FN=₹50k, FP=₹2k), the alert budget (50/day), and every path/seed/setting used by every later script — nothing downstream is hard-coded | — |
| 1 | **Data collection / ingestion** | `data/raw/data_Q*_20XX/*.csv` → `src/profile.py` → `src/ingest.py` → `data/processed/*.parquet` | `profile.py` scans all raw CSVs with DuckDB (never loads 45GB into pandas) to count failures/drive-days/null-rates per drive model, and that report picks the active drive model (`TOSHIBA MG08ACA16TEY`). `ingest.py` then re-scans the raw CSVs, keeps only that model's rows, keeps every drive that ever fails plus a sampled 10% of healthy drives (sampled **by drive**, not by row), and writes one small Parquet file per quarter | Runs once, over **all 4 quarters** (train+val+test+drift) — it doesn't yet know which rows will become train/val/test |
| 2 | **Labelling** | `data/processed/*.parquet` → `src/labels.py` → `data/processed/labelled.parquet` | Adds `label_30d` (fails within the next 30 days). Drops the failure day itself and anything after it; drops rows in the final 30 days of the dataset for drives that never fail (unknowable) | All quarters, before splitting |
| 3 | **Analysis (EDA)** | `data/processed/labelled.parquet` → `src/eda.py` → `reports/eda/eda_findings.md` + `reports/eda/*.csv` | Class balance, missingness, skew/outliers, correlation, single-feature PR-AUC, leakage scan, positive-rate by location/age. **Looks only at the train quarter (2025 Q3)** — this is what decides the cleaning rules in the next step | **Train only** |
| 4 | **Preprocessing & feature engineering** | `labelled.parquet` → `src/features.py` → `data/processed/features.parquet` (+ `TrainOnlyCleaner` inside the model pipeline) | Builds rolling 7/14-day diffs, "days since first non-zero," peer-deviation, drive-age/power-on-days features (all computed from each drive's own past only). `TrainOnlyCleaner` (drop constant/correlated columns, clip outliers, log-transform heavy tails) is a **pipeline step**, so it's refit on whichever training rows it sees at that moment, never computed once globally | Feature *table* built over all quarters; the *cleaning rules* are always fit on train-only data, every time |
| 5 | **Splitting** | `features.parquet` → `src/split.py` | `assign_splits()` cuts by **quarter role**, not randomly: 2025 Q3 = train, 2025 Q4 = validation, 2026 Q1 = test, 2026 Q2 = drift-demo — then removes the last `horizon_days` (30) days of train and of validation (**purge gap**), because those rows' labels depend on data belonging to the next quarter. `check_splits()` asserts the gap is actually ≥30 days. `make_cv_folds()` then cuts **train only** into 4 expanding-window folds (each with its own purge gap) for hyperparameter tuning | **This is the 3-way split: Train (Q3 2025) → Validation (Q4 2025) → Test (Q1 2026), time-ordered, never shuffled/random**, plus Q2 2026 held back purely to simulate "drift a few months later" |
| 6 | **Baselines** | `features.parquet` splits → `src/evaluate.py` → `reports/baselines.csv` | "Never fails" and a simple SMART-threshold rule, scored on validation, to prove accuracy is meaningless (98.5% accuracy, 0 recall) before any real model is trained | Trained on nothing / a fixed rule; scored on **validation** |
| 7 | **Model training (comparison)** | train split + val split → `src/train.py` → `reports/model_comparison.csv` + MLflow runs under `mlruns/` | Fits **4 algorithms** (`lr_l1`, `lr_l2`, `rf`, `xgb`) × **4 imbalance strategies** (`none`, `class_weight`, `smote`, `undersample`) = 16 pipelines, **fit on train, scored on validation**, compared by validation PR-AUC. Winner: **Random Forest** | Fit on **train**, scored on **validation** |
| 8 | **Hyperparameter tuning** | train split → `src/tune.py` → `models/model_bundle.joblib` | Random search over the winning algorithm's hyperparameters (`max_depth`, `min_samples_leaf`, `n_estimators`), evaluated with **time-aware, purge-gapped expanding-window CV inside train only** (never touches validation/test), picking a stable (low fold-std), high-PR-AUC configuration. Saves the final fitted pipeline + feature list as the model bundle | **Cross-validated within train only** |
| 9 | **Threshold selection (part of "model evaluation")** | val split + `model_bundle.joblib` → `src/threshold.py --step freeze` → `reports/threshold.json`, threshold written into the bundle | Sweeps 200 thresholds on **validation scores only**, picks the one minimising `FN×₹50k + FP×₹2k` subject to the 50-alerts/day budget, and **freezes** it into `model_bundle.joblib` | **Validation only** |
| 10 | **Final model evaluation** | test split + frozen bundle → `src/threshold.py --step test` → `reports/test_results.json` | Scores **test, exactly once**, with the already-frozen threshold (refuses to re-run without `--force`, to prevent "peeking" on test). Also refits the same config on a deliberately wrong random row-level split to **measure and show leakage inflation** (+0.23 PR-AUC) | **Test — touched exactly once** |
| 11 | **Ablation (extra evaluation)** | features + splits → `src/ablation.py` → `reports/ablation_results.csv` | Retrains with/without location columns (and `is_legacy_format`) to check they help and aren't a leaky proxy | Train/validation, same split discipline |
| 12 | **Deployment / serving** | `model_bundle.joblib` → `src/score.py` (batch) and `app/api/` + `app/ui/` (online) | `score.py` scores all current drives nightly, keeps the top-K by risk, explains each with SHAP/coefficient-based `top_contributors`, writes the daily CSV. FastAPI loads the bundle once and exposes it over REST, reusing `src/features.py`/`src/score.py` so batch and API scores can never disagree. Streamlit calls only the API | New, unlabelled "production-like" data (no split role — this is live scoring) |
| 13 | **Model monitoring** | new quarter's features vs train's features → `src/monitor.py` → `reports/drift_status.json`, `reports/monitoring_report.csv` | Computes **PSI** per feature between train and the drift quarter (2026 Q2), weekly mean predicted probability and (if labels become known later) weekly recall/precision, and raises `stable` / `warning` / `retrain`. Actual result here: `retrain` (16 features drifted) | Compares **train (reference)** vs **drift quarter (current)** |
| 14 | **Rollout (process, not code)** | `reports/rollout_plan.md` | Documents shadow mode → canary → full rollout → rollback, to be followed if/when a retrain happens | — |

**The one idea to repeat to students until it sticks:** this is **not** a random 80/10/10
split. It's **train = Q3 2025, validation = Q4 2025, test = Q1 2026, in strict time order**,
with a 30-day gap purged out at each boundary — because in production you always train on
the past and are judged on the future, never the reverse. §7 below goes into exactly why.

---

## 1. The business problem (why this project exists at all)

A data centre runs hundreds of thousands of drives. Two ways to handle drive failure:

- **React** — wait for a drive to die, then do an emergency rebuild. Risky (possible data
  loss) and expensive.
- **Replace everything early** — wasteful, most drives are healthy.

The real solution: **predict** which drives are about to fail and replace *only those*,
*before* they fail. That's "predictive maintenance."

**Costs are asymmetric** (this drives almost every later decision in the project):

| Error | What it means | Cost (assumed, `config.yaml`) |
|---|---|---|
| False Negative (missed failure) | Drive fails, we didn't warn anyone | ₹50,000 (emergency rebuild, data-loss risk) |
| False Positive (false alarm) | We flagged a healthy drive | ₹2,000 (one unnecessary early swap) |

Because a missed failure is **25x** more expensive than a false alarm, the whole system is
tuned to catch failures (high recall) even if that means some wasted swaps (lower precision).

---

## 2. The raw data — what is actually inside it

**Source:** [Backblaze Drive Stats](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data) — a real, public dataset a cloud storage company publishes about
its own data centre drives. One CSV per day, one row per drive that was alive that day.

Example row (from `data/raw/data_Q1_2026/2026-01-01.csv`, confirmed by reading it directly):

| date | serial_number | model | capacity_bytes | failure |
|---|---|---|---|---|
| 2026-01-01 | 000a43e7dee60010 | DELLBOSS VD | 480036847616 | 0 |

That one file alone has **197 columns**. They fall into groups:

| Group | Example columns | Meaning |
|---|---|---|
| Identity | `date`, `serial_number`, `model`, `capacity_bytes` | which drive, which day, how big |
| **Target** | `failure` | `1` **only on the drive's last recorded day**, else `0`. This is NOT the label we predict — see §3. |
| Location | `datacenter`, `cluster_id`, `vault_id`, `pod_id`, `pod_slot_num` | physically where the drive lives |
| Format | `is_legacy_format` | an old vs. new Backblaze reporting schema flag |
| **SMART** | `smart_5_raw`, `smart_9_raw`, `smart_194_raw`, ... (~180 columns) | the drive's own self-diagnostic sensors |

**SMART** = Self-Monitoring, Analysis and Reporting Technology — counters built into every
hard drive's firmware. Each drive model exposes a different subset. The ones this project
actually uses (chosen because they're populated and meaningful for the selected drive model):

| SMART ID | Standard meaning | Why it matters for failure prediction |
|---|---|---|
| 5 | Reallocated Sectors Count | Sectors gone bad and swapped — rising = physical wear |
| 9 | Power-On Hours | Drive age — older drives fail more |
| 187 | Reported Uncorrectable Errors | Data the drive could not read correctly |
| 188 | Command Timeout | Drive is struggling to respond in time |
| 194 | Temperature | Heat accelerates failure |
| 197 | Current Pending Sector Count | Sectors suspected bad, awaiting reallocation |
| 198 | Offline Uncorrectable Sector Count | Confirmed bad sectors |
| 192/193/196 | Power-off retract / load-cycle / reallocation event counts | Mechanical wear indicators |
| 241/242 | Total LBAs written/read | How hard the drive has been worked |

Each SMART ID has two columns: `_raw` (the actual counter) and `_normalized` (a vendor score,
roughly 100=healthy → low=unhealthy, not standardised across vendors, so it's treated as just
another number, not trusted blindly).

**Important real-world messiness, confirmed in this repo's data:**
- Both **HDDs and SSDs** are mixed into the raw files (e.g. `DELLBOSS VD`, `CT250MX500SSD1`
  are SSD/boot-drive models). SSDs fail completely differently and report different SMART
  attributes, so **they are never mixed with HDDs in one model** — see `config.yaml`'s
  `ssd_model_patterns` filter.
- Most SMART columns are **empty (null)** for most drive models — a drive only reports
  attributes its own firmware implements. That's why `src/profile.py` exists: it scans all
  raw files first and tells you, per drive model, which columns actually have data.
- There are **~45 GB** of raw CSVs across 4 quarters. You cannot load this into memory as
  pandas — hence DuckDB (a SQL engine that queries files directly off disk) is used in
  `src/profile.py` and `src/ingest.py` to filter down to a manageable size *before* anything
  touches pandas.
- **Never open these CSVs in Excel.** Excel silently rounds huge integers like
  `capacity_bytes` and mangles serial numbers that look like scientific notation. Always
  read with pandas/DuckDB, with explicit dtypes (string for serial/model, int64 for capacity,
  explicit `YYYY-MM-DD` date format — spreadsheets show dates as `DD-MM-YYYY` and naive
  parsing will swap day/month).

### Why 4 quarters, each with a fixed "role"?

| Quarter | Role | Used for |
|---|---|---|
| 2025 Q3 | **train** | fit the model |
| 2025 Q4 | **validation** | choose hyperparameters, threshold, compare algorithms |
| 2026 Q1 | **test** | touched exactly **once**, right at the end, to report a final honest number |
| 2026 Q2 | **drift** | pretend this is "a few months later in production" — check if the model is going stale |

This mirrors real ML practice: you are never allowed to let validation or test information
leak into decisions made before them (see §7).

---

## 3. The label — what we're actually predicting

The raw `failure` column only says "this was the drive's last day." We need: **"will this
drive fail within the next 30 days?"** That's a different column, built in `src/labels.py`:

```
label_30d = 1   if the drive has a failure date, AND
                  today is strictly before that failure date, AND
                  the failure date is within 30 days from today
            else 0
```

Two subtle but critical rules, both implemented and unit-tested:

1. **Drop the failure day itself and everything after it.** On its last day a drive is
   already dead/removed — a model couldn't act on it anyway, and leaving those rows in would
   let the model "see" the outcome it's supposed to predict (leakage).
2. **Drop rows in the final 30 days of the dataset for drives that never fail** *in the data
   we have*. We genuinely don't know if they fail the day after the data ends — labelling
   them `0` would be a guess dressed up as ground truth.

This is why the **purge gap** exists later in splitting too (§7) — the same 30-day lookahead
logic means a row near a split boundary can only be safely labelled if the data needed to
resolve its label (up to 30 days later) stays on the same side of the boundary.

---

## 4. Why Parquet for processed data, but CSV stays for raw

| | Raw (`data/raw/*.csv`) | Processed (`data/processed/*.parquet`) |
|---|---|---|
| Format | CSV (as Backblaze ships it) | Parquet |
| Why | It's the original source of truth — never modified, kept read-only | Project-generated intermediate/final tables, re-read dozens of times by later pipeline steps |

Reasons Parquet is used once data is *ours* to shape:
1. **Columnar + compressed** — typically 5–10x smaller on disk than CSV, and a query that
   only needs 10 of 90 columns only reads those 10 columns, not the whole file.
2. **Preserves exact dtypes** — `capacity_bytes` stays a true `int64`, dates stay real
   `datetime64`, nothing gets silently turned into a float or string and back (the Excel
   problem, avoided programmatically too).
3. **Fast repeated reads** — `features.parquet` alone is read by `train.py`, `tune.py`,
   `threshold.py`, `ablation.py`, `monitor.py`, the API, and the dashboard. CSV would be
   slower and riskier (re-parsing dates/ints every time) for every one of those reads.
4. CSV is still used for the one output meant for a **human to open directly**:
   `reports/daily_replacement_list_<date>.csv` — because that file's whole purpose is to be
   opened by an engineer, not re-processed by code.

---

## 5. Exploratory Data Analysis (`src/eda.py`) — train data only

**Rule: EDA only ever looks at the train quarter.** If you peek at validation/test while
deciding what to clean or engineer, you're letting those sets influence your decisions —
a subtle form of leakage.

Actual findings for the active drive model (`TOSHIBA MG08ACA16TEY`), from
`reports/eda/eda_findings.md`:

- **66,728 rows, 821 drives, 247 of them eventually fail.**
- **Positive rate (label_30d=1): 9.52%** of rows in train. (Note: this is unusually high for
  this problem because, per repo notes, this drive model's failures are heavily concentrated
  in the train quarter — validation/test see positive rates closer to 1.5–1.8%. This is a
  real property of the data, not a bug — flagged explicitly in `eda_findings.md`/memory.)
- **7 heavy-tailed SMART columns** (e.g. `smart_5_raw`, `smart_198_raw`) — a few drives have
  enormous counter values while most have ~0. → decision: log-transform these.
- **5 pairs of highly correlated columns** (e.g. a `_raw` and `_normalized` version of the
  same attribute moving together). → decision: drop one of each pair (redundant information
  just adds noise/instability to linear models).
- **Top single-feature predictors** (ranked by each feature's own PR-AUC against the label,
  before any model is built): `smart_242_raw` (total LBAs read), `smart_9_raw` (power-on
  hours/age), `smart_5_raw` (reallocated sectors), `smart_193_raw`, `smart_196_raw`,
  `smart_198_raw`. This matches domain intuition: **old, heavily-used, error-accumulating
  drives fail more** — a good sanity check that the data makes sense before building any model.
- **No automated leakage flags found**, but still manually reviewed.

Every decision this file lists (clip+log heavy tails, drop correlated columns, add missing
indicators) becomes a literal rule inside `TrainOnlyCleaner` in `src/features.py` — EDA isn't
just a report, it's the specification for preprocessing.

---

## 6. Feature engineering (`src/features.py`)

Raw SMART values are just today's snapshot. The model needs **trends**, because a drive
whose error counter just jumped from 0→500 is far scarier than one that's been steady at 500
for a year. All of these are built as **self-merges against the same drive's own past rows**,
so by construction nothing can look at the future:

| Feature | What it is | Why |
|---|---|---|
| `<attr>_diff7`, `<attr>_diff14` | Value today minus value 7 / 14 days ago | Captures a *recent* worsening trend, not just an absolute level |
| `days_since_first_<attr>` | Days since this attribute first went above 0 | "How long has this problem existed" |
| `<attr>_dev_model` | Today's value minus the average of all drives of the *same model* on the *same day* | Is this drive unusually bad **compared to its peers today** (controls for e.g. a firmware-wide counter bump) |
| `drive_age_days` | Days since this drive's first seen date in the data | Simple age proxy |
| `power_on_days` | `smart_9_raw / 24` | Power-on hours converted to days |
| Location columns (`datacenter`, `vault_id`, `pod_id`, ...) | Numeric-encoded | Tested, not assumed — see the ablation in §13 |

### `TrainOnlyCleaner` — the most important design detail in this codebase

This is a custom scikit-learn transformer, **living inside the pipeline itself**, that:
1. Drops constant columns.
2. Drops one column from each highly-correlated pair.
3. Clips outliers to the 0.1–99.9 percentile range (winsorising).
4. Log-transforms heavy-tailed columns.

**Why it must be a pipeline step and not a one-off script:** every time the pipeline is
re-fit on a different slice of data (a cross-validation fold, the full train set, a fold
inside hyperparameter search), these rules (which columns are "constant," what the clip
limits are, what's "heavy-tailed") are **recomputed from only that slice's training rows**.
If you computed them once, globally, up front, you'd be leaking a little bit of
validation/test information into every row's cleaning rules — a classic, easy-to-miss leak.

---

## 7. Splitting and leakage prevention (`src/split.py`) — the concept most worth teaching

```mermaid
timeline
    title Time-based split with a purge gap
    2025 Q3 (train) : last 30 days removed (purge)
    2025 Q4 (validation) : last 30 days removed (purge)
    2026 Q1 (test) : evaluated once
```

**Why a "purge gap"?** The label of a row depends on failures up to 30 days *in the future*.
A row dated e.g. 5 days before the end of the train quarter needs Q4 data to know its true
label. If you kept that row in train, the model's training labels would be quietly informed
by validation-period facts — the exact kind of leakage that makes a model look great in
development and fail in the real world. So the last `horizon_days` (30) days of train and of
validation are **dropped entirely**, not relabeled.

`check_splits()` is a hard assertion: train's last date must be strictly before validation's
first date, with a gap ≥ 30 days — and the same for validation → test. If anyone edits the
split logic and breaks this, the pipeline raises instead of silently producing a leaky model.

**A drive can legally appear in more than one split.** In real production the same drive
gets scored again the next day, month after month — the model *must* handle a previously-seen
drive at a new point in time. That's not leakage, it's realistic. But the project also
reports results **restricted to drives never seen in training** (the ablation's "unseen
drives" experiment) to separately check generalisation to brand-new drives.

**The leakage demonstration you already have evidence of:** `src/threshold.py`'s final test
step deliberately also fits the *exact same model* on a **wrong**, random 80/20 row-level
split (mixing a drive's days across train and test) and compares. Actual numbers from
`reports/test_results.json`:

| Split method | PR-AUC |
|---|---|
| Correct time-based split (test) | **0.188** |
| Wrong random row-level split | **0.420** |

**+0.23 PR-AUC of pure leakage inflation** — the random split looks more than twice as good,
for the *same model*, purely because it let the model see each drive's near-future rows
during training. This is the single most convincing classroom demo in the whole project:
**a better-looking number can simply mean a more leaky evaluation, not a better model.**

---

## 8. Baselines and the accuracy trap (`src/evaluate.py`, `reports/baselines.csv`)

| Baseline | Accuracy | Precision | Recall | PR-AUC |
|---|---|---|---|---|
| **"never fails"** (always predicts 0) | **98.5%** | 0 | 0 | 0.015 |
| Simple SMART threshold rule | 86.3% | 0.031 | 0.266 | 0.019 |

This is the whole point of §7.1 of the PRD: **a model that never finds a single failing
drive still scores 98.5% accuracy**, because failures are under 1.5% of rows. If you only
looked at accuracy, "never fails" would look like a near-perfect model. This is why accuracy
is reported only to show it's useless, and PR-AUC/recall become the real metrics (§9).

---

## 9. Metrics — precision, recall, F1, ROC-AUC, PR-AUC, and the confusion matrix

### The confusion matrix for *this* use case

The dashboard's heatmap (Model Performance page) is laid out as:

| | Predicted **healthy** | Predicted **failing** |
|---|---|---|
| Actually **healthy** | TN — correctly left alone | FP — **false alarm** (₹2,000) |
| Actually **failing** | FN — **missed failure** (₹50,000) | TP — caught it in time |

What to *observe*, in order of importance for this use case:
1. **FN (bottom-left)** — the number you most want small. Every one is a drive that will die
   unannounced. This is why **recall** (`TP / (TP + FN)`) — "of all drives that actually
   failed, what fraction did we catch?" — is the primary metric.
2. **FP (top-right)** — you want this *controlled*, not zero. Too many and engineers stop
   trusting/acting on the list (alert fatigue). This is **precision** (`TP / (TP + FP)`) —
   "of all drives we flagged, how many were actually going to fail?" — used as a **guardrail**,
   not the primary target.
3. **TN (top-left)** — the overwhelming majority of drives, correctly ignored. Large but
   uninteresting — this is exactly what inflates accuracy and makes it misleading here.

Actual test-set confusion matrix (`reports/test_results.json`, threshold = 0.1508):

```
TN = 45,836   FP = 2,755
FN =    568   TP =   314
```

→ recall = 314/(314+568) = **35.6%** (we catch about a third of real failures within the
alert budget), precision = 314/(314+2755) = **10.2%** (about 1 in 10 flags is a real
upcoming failure). Given the 25:1 cost asymmetry, this trade (many false alarms, for the
failures we do catch) is the intended, deliberate shape — not a flaw.

### Does precision/recall/AUC "change after training," and do we need to care about them *during* training too? (direct answer to your question)

Both are true, at **different stages**:

**Stage 1 — while choosing the algorithm/hyperparameters (training-time concern):**
The trained model doesn't output "failing / not failing" — it outputs a **continuous risk
score** between 0 and 1 for every drive (`predict_proba`). **ROC-AUC and PR-AUC are
threshold-independent**: they're computed by sweeping *every possible* threshold and looking
at the whole curve, so they measure "does this model's score correctly *rank* real failures
above healthy drives," independent of any cutoff. This is exactly why `train.py`/`tune.py`
compare algorithms using **PR-AUC**, not precision/recall at some arbitrary threshold — you
need a single, threshold-free number to compare 16 model/strategy combinations fairly. A
model with poor PR-AUC cannot be rescued by picking a clever threshold later — the ranking
itself is bad, and that can only be fixed by better features, a better algorithm, or
regularisation.

**Stage 2 — after the model is fixed, choosing the threshold (serving-time concern):**
Once one model is picked and frozen, precision/recall/F1/the confusion matrix are **all
functions of wherever you cut the same fixed score**. Moving the threshold doesn't retrain
anything — it only changes which drives count as "flagged." That's exactly what the
**what-if slider** on the Model Performance dashboard page does: it recomputes
precision/recall/F1/cost instantly from the *same* saved validation scores at a new cutoff
you pick — no model involved, pure arithmetic on numbers already computed.

**So: you need good PR-AUC from training to have a model worth deploying at all, and
*separately* you need a sensible threshold to decide what to act on.** A bad model can't be
fixed by threshold tuning; a good model with a badly-chosen threshold also fails in practice
(too many false alarms, or too many missed failures). The project treats these as two
separate, sequential decisions on purpose (§11 and §15 below), and test data is never used
for either decision until the very end (§7).

### What happens if you move the threshold? (direct answer)

| Move threshold... | Alerts/day | Recall | Precision | Typical effect |
|---|---|---|---|---|
| **Down** (e.g. 0.15 → 0.05) | ↑ more drives flagged | ↑ catches more real failures | ↓ more false alarms | Fewer missed failures, but risks alert fatigue and higher false-alarm cost |
| **Up** (e.g. 0.15 → 0.30) | ↓ fewer drives flagged | ↓ misses more real failures | ↑ fewer false alarms | Cheaper on false alarms, but risks a costly missed failure |

This is a pure trade-off along the same ranked list — there is no threshold that improves
both at once (unless the underlying model/ranking itself improves).

---

## 10. Handling class imbalance (`src/train.py`)

Failures are ~1–9% of rows depending on quarter — a classic imbalanced classification
problem. Three strategies, compared **in this preference order** (per PRD §FR-9), **only
ever applied to the training fold**, never to validation/test:

| Strategy | What it does | Risk |
|---|---|---|
| `class_weight="balanced"` | Makes the model pay more attention to minority-class mistakes during training, without changing the data | Safest, no synthetic data |
| SMOTE (oversampling) | Invents synthetic minority-class rows by interpolating between real ones | Can create unrealistic drives if used carelessly — capped at 500k rows for speed/stability here |
| Random undersampling | Throws away majority-class (healthy) rows until classes are closer to balanced | Throws away real data; a custom `_SafeRandomUnderSampler` in this repo **skips** it if the minority:majority ratio is already at/above target (true here, because this drive model's failures are concentrated in train) |

Implemented with **imblearn's `Pipeline`** (not plain scikit-learn's), which guarantees
SMOTE/undersampling run only inside `.fit()` on training folds — `.predict()` never resamples
validation or test data.

---

## 11. Regularisation (L1 / L2 logistic regression)

- **L2** (`lr_l2`) — shrinks all coefficients smoothly, good when features are correlated
  (stability).
- **L1** (`lr_l1`) — can shrink coefficients **exactly to zero**, effectively doing automatic
  feature selection. Tuned via `C` (inverse of regularisation strength λ — smaller `C` =
  stronger regularisation).

Actual surviving features from `reports/l1_selected_features.csv` (largest |coefficient|
first): `smart_9_raw` (+, power-on hours/age), `smart_5_normalized` (−), `smart_194_raw`
(temperature, −), `smart_193_raw` (+), `smart_198_raw_dev_model` (+, deviation from peers),
plus several "missing-value indicator" columns (meaning: *whether a SMART value was even
reported at all* is itself predictive — some drives report fewer attributes right before
failing). This list is the "short note comparing attributes selected by L1 against domain
knowledge" the PRD asks for — power-on hours and reallocated-sector counters surviving
matches straightforward domain intuition (older + more worn-out drives fail more).

---

## 12. Algorithm selection — why Random Forest won, out of 4 candidates

Four algorithms × four imbalance strategies = 16 combinations, all logged to MLflow and
`reports/model_comparison.csv`. Sorted by validation PR-AUC (the primary comparison metric,
§9):

| Rank | model | strategy | val_pr_auc | train_pr_auc | overfit_gap |
|---|---|---|---|---|---|
| 1 | **rf** | undersample (no-op)/none | **0.0666** | 1.00 | 0.933 |
| 2 | xgb | class_weight | 0.0575 | 1.00 | 0.942 |
| 3 | rf | class_weight | 0.0573 | 1.00 | 0.943 |
| 4 | rf | smote | 0.0477 | 1.00 | 0.952 |
| 5 | lr_l2 | undersample/none | 0.0405 | 0.163 | 0.123 |
| ... | | | | | |
| last | xgb | smote | 0.0306 | 1.00 | 0.969 |

What this table teaches:

1. **Random Forest wins on the metric that matters (PR-AUC)** — it ranks real failures
   above healthy drives better than Logistic Regression or XGBoost on this validation set.
2. **Every tree model overfits massively** (train PR-AUC ≈ 1.0, i.e. it near-perfectly
   memorises training rows) — but RF's validation score still comes out on top despite that,
   because **bagging** (RF trains many trees on random subsets and averages them) smooths
   out individual trees' memorisation, whereas **boosting** (XGBoost fits trees sequentially
   to correct previous errors) tends to chase noise harder on a dataset this small and this
   imbalanced.
3. **Logistic Regression barely overfits at all** (gap ≈ 0.12) but its ceiling is lower — a
   linear model can't capture the nonlinear interactions between SMART attributes as well as
   a tree ensemble can here. Good to show as "least overfit ≠ best."
4. This is also directly visible in `reports/tree_depth_gap.csv`: as `max_depth` increases,
   **Random Forest's validation PR-AUC keeps improving** (0.031 → 0.056 → 0.092 at depths
   3/6/12) even as its overfit gap grows, while **XGBoost's validation PR-AUC gets worse**
   with depth (0.038 → 0.034 → 0.023). Same recipe (more complexity), opposite effect —
   a great illustration of why "compare algorithms on held-out data, don't assume one always
   wins."
5. After this comparison picked **Random Forest**, `src/tune.py` ran a **time-aware,
   purge-gapped cross-validation random search** (not just one validation split) over
   `max_depth`, `min_samples_leaf`, `n_estimators` to pick final hyperparameters robustly
   (favouring configurations with low fold-to-fold variance, not just the single highest
   mean score) — landing on `max_depth=6, min_samples_leaf=10, n_estimators=100` for the
   frozen model, a **deliberately shallower** tree than the depth-12 ablation above, trading
   a bit of raw validation PR-AUC for stability across time folds.

**Algorithm-selection factors from the PRD (§7.6), applied:** tabular + large data favours
tree ensembles; nightly batch scoring has no tight latency limit, so a heavier model is fine;
Logistic Regression is kept as an interpretable baseline and for L1 feature-selection
insight even though it isn't the deployed model.

---

## 13. Ablation study — do location columns help? (`src/ablation.py`)

| Experiment | PR-AUC | Recall@threshold |
|---|---|---|
| A — with location columns | 0.0711 | 0.179 |
| B — without location columns | 0.0659 | 0.153 |
| C — without location and `is_legacy_format` | 0.0659 | 0.153 |

Location features make a **small but real** positive difference here, so they're kept — but
this was *tested*, not assumed (location could easily have been a leaky proxy, e.g. "one
vault happens to hold an old batch of drives" — reviewed explicitly in the PRD leakage
checklist). The "unseen drives/vaults" experiments (D) are empty in this run — a known,
documented limitation: the drive sampling (`select_drives()` in `src/ingest.py`) keeps the
same global sample of drives across every quarter, so every validation/test drive was also
present in train. It's a real data-scope limitation worth discussing with students, not a bug.

---

## 14. Threshold selection and the cost model (`src/threshold.py`)

Accuracy can't pick a threshold here (nearly every threshold scores >95% accuracy, since
positives are so rare). Instead:

1. Sweep 200 candidate thresholds (0.0 → 1.0) on **validation only**.
2. At each threshold, compute `total_cost = FN × ₹50,000 + FP × ₹2,000`.
3. Keep only thresholds that respect the **alert budget** (`alert_budget_k = 50`/day — a team
   can realistically only inspect ~50 drives/day).
4. Pick the lowest-cost threshold among those.
5. **Freeze it** — save it inside `models/model_bundle.joblib` — and never move it again
   except through this same disciplined re-run.

Actual frozen result (`reports/threshold.json`): **threshold = 0.1508**, recall = 17.9%,
precision = 8.3%, ~18.7 alerts/day on validation. Then test is scored **exactly once** with
this frozen number (`reports/test_results.json`) — `src/threshold.py --step test` literally
refuses to run twice unless you pass `--force`, to stop anyone "peeking and re-trying" on
test, which would itself become a leak.

---

## 15. Monitoring and drift (`src/monitor.py`) — is the model going stale?

**PSI (Population Stability Index)** measures how much a feature's distribution has shifted
between training time and now. Rule of thumb: PSI < 0.1 stable, 0.1–0.2 some shift, > 0.2
"this feature looks meaningfully different now — be suspicious of the model's predictions."

Your actual drift report (`reports/drift_status.json`), comparing train (2025 Q3) against the
Q2 2026 "drift demo" quarter:

```json
{"status": "retrain", "reason": "16 features exceed the PSI threshold (>= 3)"}
```

This is **expected and correct**, not a failure: by Q2 2026 the whole fleet of drives is
~9 months older than when the model was trained, so SMART distributions (wear, error
counts) have genuinely shifted. The monitor correctly recommends **retrain**, which is
exactly the point of building this check at all — catching that a model has gone stale
*before* it silently degrades in production, rather than finding out from missed failures.
The Drift Monitor dashboard page shows this as a coloured banner (green=stable,
orange=warning, red=retrain) plus a bar chart of PSI per feature against the 0.2 line.

---

## 16. Rollout plan (`reports/rollout_plan.md`)

A deliberately *non-automated*, documented plan (this is "designed," not actually executed,
per the PRD's non-goals):

1. **Shadow mode** — run the new model silently alongside the current one for 1–2 weeks,
   compare without acting on it.
2. **Canary** — apply its recommendations to a small subset of datacentres/vaults only.
3. **Full rollout** — once canary metrics match/beat expectations.
4. **Rollback** — keep the previous model + its frozen threshold always available; revert
   immediately if recall drops or alerts spike.

---

## 17. Batch scoring — the nightly job (`src/score.py`)

This is the **one shared source of truth** for turning features into a score — both the
nightly batch script and the live API call the exact same functions, so they can never
silently disagree (training-serving skew):

1. Take each drive's recent (~14+ days) snapshots.
2. Build the same features as training (`build_feature_table`, from `src/features.py`).
3. `score_snapshots()` — run the frozen pipeline's `predict_proba`, compare to the frozen
   threshold → `risk_score` + `flagged`.
4. Keep only the top `alert_budget_k` (50) drives by risk score.
5. `top_contributors()` — explain *why* a drive is flagged, using **SHAP** (tree models) or
   coefficient×value (linear models), returning its top 3 most influential features.
6. Write `reports/daily_replacement_list_<date>.csv` — the literal output a reliability
   engineer is meant to open.

---

## 18. The FastAPI service (`app/api/main.py`, `service.py`)

Loads the model bundle **once** at startup (not per-request — important for latency). Every
endpoint, what it returns, and why it exists:

| Endpoint | Returns | Why |
|---|---|---|
| `GET /health` | `{"status": "ok", "model_loaded": true/false}` | Dashboard checks this first; shows a clear error instead of a crash if the API or model isn't ready |
| `GET /model-info` | model name, active drive model, train/val/test quarter, frozen threshold, horizon | "What exactly am I looking at" |
| `GET /replacement-list?date=&top_k=` | the ranked list for a date, each row with `risk_score`, `flagged`, location, `top_contributors` | The core product output |
| `GET /drives/{serial}/history?days=` | that drive's recent SMART history | Powers the Drive Detail trend charts |
| `GET /performance` | validation metrics, test metrics (if run), raw validation scores | Powers the Model Performance page, including the what-if slider |
| `GET /drift-status` | `{"status", "reason", "psi_table"}` | Powers the Drift Monitor page |
| `POST /score` | score **one drive** from submitted recent snapshots | Simulates "online" scoring of a single drive on demand; reuses `src/features.py`/`src/score.py` exactly, so it can never drift from batch results |

Every error (unknown drive, model not loaded, wrong drive model, insufficient history)
returns a consistent `{"error", "detail"}` JSON with a proper 4xx code — try
`GET /drives/does-not-exist/history` in `/docs` (FastAPI's interactive Swagger UI at
`http://localhost:8000/docs`) to see this for yourself.

---

## 19. The Streamlit dashboard — what each page shows and what to look at

The dashboard **only ever talks to the API**, never reads files directly — if the API isn't
running, every page shows a clear error with a retry button (check `app/ui/api_client.py`).

### Home page
Four headline numbers: drives flagged today, frozen threshold, model name, training period.
Also the first `/health` check gate.

### Page 1 — Replacement List
A date picker + Top-K slider, calling `/replacement-list`. Rows above the frozen threshold
are highlighted red. This is literally "today's work order" for an engineer — the columns
to look at are `risk_score` (how confident), and `top_contributors` (why — which SMART
attributes drove this score up). Downloadable as CSV.

### Page 2 — Drive Detail
Pick any drive (from today's list, or by typing a serial number) → line chart of its SMART
attribute trends over the last 30 days (`/drives/{serial}/history`), plus its risk score and
top contributors if it's on today's list. **What to look at:** does the chart visibly show a
counter climbing right before the risk score got high? That's the model's reasoning made
visible.

### Page 3 — Model Performance
- **Validation metrics** — precision/recall/cost/alerts-per-day at the frozen threshold
  (still "adjustable" conceptually — this is the set used to choose the threshold).
- **Test metrics** — explicitly labelled "final, not adjustable" — the one-time, frozen,
  honest number.
- **What-if threshold slider** — move it and watch precision/recall/F1/cost/confusion-matrix
  update **instantly**, computed on the *same* saved validation scores (`src/evaluate.py`'s
  `compute_metrics`) — this is the live demonstration of §9's "threshold is a post-training
  decision" point. **What to look at:** drag it to 0 (everything flagged: recall→1, precision→
  terrible) and to 1 (nothing flagged: recall→0) to feel both extremes, then find where cost
  is minimised — that's roughly where the frozen 0.1508 sits.

### Page 4 — Drift Monitor
Coloured status banner (`/drift-status`) + a PSI bar chart per feature with a red dashed line
at the 0.2 alert threshold. **What to look at:** which specific SMART features crossed the
line — that tells you *what changed* about the fleet, not just *that* something changed.

---

## 19.1 The conversational layer — classic chatbot vs. Gen AI chatbot (optional)

Two optional chat interfaces sit beside the dashboard, each in its own isolated virtual
environment, each talking to the main API only (never reading files directly) — the same
"API is the only boundary" rule as the dashboard.

**`chatbot/` — classical NLP, no LLM.** A trained bag-of-words or LSTM classifier
(`chatbot/nlu.py`) predicts one of 13 fixed intents from the user's text; separate regex
(`chatbot/entities.py`) pulls out a serial number, a top-K count, a date, etc.; a dialogue
manager (`chatbot/dialogue_manager.py`) maps the intent to the matching API call; and the
reply is always one of a fixed set of templates (`chatbot/responses.py`) — nothing is
generated. This is the "classical NLU" teaching contrast to everything else in this project:
small, fully-interpretable, closed-set.

**`genai_chatbot/` — Gemini-based Gen AI assistant.** A newer, separate app that answers
free-form questions using Google's Gemini API with **function-calling**: Gemini itself
decides which of the same five read-only API endpoints to call (and with what arguments),
the app executes the call and feeds the result back, and Gemini writes the final
natural-language reply. Two things worth teaching here:

- **Grounding, not hallucination, for facts:** every number in a Gen AI chatbot reply came
  from an actual tool call to the real API — the app builds a citation like
  `get_replacement_list(top_k=10)` from the tool calls it actually executed, rather than
  trusting the model to say where its numbers came from. The surrounding *phrasing* is still
  model-generated and should be read with that in mind.
- **Graceful degradation:** if Gemini is unreachable (no key, network error, quota limit),
  the app automatically falls back to answering with the *classical* `chatbot/` pipeline
  instead — and says so, visibly, in the reply. This is a good example of designing a system
  so an external AI service dependency degrades to something still useful, rather than just
  failing.

```mermaid
flowchart LR
    Q[User question] --> GC[Gemini: decide which tool to call]
    GC --> T[tools.py: call the real API]
    T --> GC
    GC --> R[Gemini: write the final reply + the app attaches citations]
    GC -. Gemini unreachable .-> FB[classic chatbot/ answers instead, visibly labelled]
```

The main dashboard also gets three small "Explain/Summarize with AI" buttons (drive detail,
performance, drift pages) that send already-fetched numbers to Gemini for a 2-3 sentence
plain-English summary — a single-turn prompt, not an agent, since the dashboard already has
the data and Gemini only needs to phrase it.

---

## 20. Folder-by-folder map of the whole repository

| Path | What it is | Generated or source? |
|---|---|---|
| `config.yaml` | Single source of truth for every path/setting (quarters, costs, thresholds, seeds) — **nothing is hard-coded in `src/`** | Source |
| `data/raw/` | Original Backblaze CSVs, read-only | Source (downloaded) |
| `data/processed/` | `*.parquet` — ingested, labelled, featured tables | Generated by `ingest.py`/`labels.py`/`features.py` |
| `src/` | The actual pipeline, one file per stage (profile → ingest → labels → eda → features → split → evaluate → train → tune → threshold → ablation → score → monitor) | Source code |
| `models/model_bundle.joblib` | The final fitted pipeline + feature list + model name/strategy + frozen threshold, all bundled together | Generated by `tune.py` + `threshold.py` |
| `reports/` | Every number/plot the pipeline produced — profiling CSVs, EDA findings, baselines, model comparison, ablation, threshold/test JSON, drift status, rollout plan, daily replacement lists, figures | Generated |
| `mlruns/` | MLflow's experiment tracking database — every training run's params/metrics/model artifact, browsable with `mlflow ui` | Generated |
| `app/api/` | FastAPI service: `main.py` (routes), `schemas.py` (Pydantic request/response shapes), `service.py` (loads model once, reads report files) | Source code |
| `app/ui/` | Streamlit dashboard: `streamlit_app.py` (home) + `pages/` (the 4 pages), `api_client.py` (thin HTTP wrapper, never reads files directly) | Source code |
| `chatbot/` | Classical NLP chatbot: trained intent classifier, regex entities, dialogue manager, templated responses — its own isolated venv | Source code (+ generated `models/`, `reports/`) |
| `genai_chatbot/` | Gemini-based Gen AI chatbot + dashboard narration: function-calling agent, automatic fallback to `chatbot/`, own FastAPI service — its own isolated venv | Source code |
| `tests/` | One pytest file per `src/`/app module — labelling edge cases, split purge-gap checks, feature leak-free checks, API error handling, etc. (24/24 passing) | Source code |
| `docs/` | PRD (full requirements) + this guide | Source/docs |

---

## 21. Direct answers to your specific questions (quick-reference)

- **"Does recall/precision/AUC change after training, or do we need to care about them while
  training?"** — Both, at different stages. ROC-AUC/PR-AUC are threshold-free and used
  *during* model/algorithm selection (§9, §12). Precision/recall/F1/confusion-matrix are
  computed *after* the model is fixed, from a chosen threshold, and **can be changed freely
  without retraining** — that's what the what-if slider demonstrates. A bad model can't be
  fixed by threshold choice; a good model still needs a sensible threshold to be useful.
- **"What is the threshold, what should I observe in the confusion matrix, what happens if I
  change it?"** — See §9 and §14. Threshold = the cutoff on the model's 0–1 risk score above
  which a drive is "flagged." Watch FN (missed failures, costly) vs FP (false alarms, cheap
  but annoying in volume). Lower it → more alerts, higher recall, lower precision. Raise it →
  fewer alerts, lower recall, higher precision.
- **"Why Parquet, not CSV, for processed data?"** — §4: compression, correct dtypes, fast
  repeated partial-column reads across ~8 pipeline stages that all reuse it. Raw stays CSV
  because that's the untouched original source.
- **"What's actually in the raw data?"** — §2: one row per drive per day, ~197 columns,
  identity + SMART sensor columns + location + a same-day-only failure flag. Confirmed by
  directly reading a file in this repo.
- **"Out of 4 algorithms, why did Random Forest win?"** — §12, with your actual
  `model_comparison.csv` numbers: highest validation PR-AUC, and — unlike XGBoost — its
  validation score kept improving as tree depth increased despite also overfitting more,
  meaning its bagging-based averaging generalises better than boosting's sequential
  error-correction on this small, highly imbalanced dataset.
- **"How did we decide on recall vs precision vs regularisation?"** — Decided from the
  **cost model**, before any model was trained (PRD §7.1–7.2): recall is primary because
  missed failures are 25x more expensive than false alarms; precision is a guardrail against
  alert fatigue; L1/L2 regularisation was compared and L1's survivors cross-checked against
  domain knowledge (§11).
- **"What are we actually predicting, and what should a user look at?"** — A 30-day failure
  probability per drive, per day. A user (reliability engineer) looks at the Replacement List
  page: `risk_score` + `top_contributors`, and swaps the drives above the highlighted
  threshold line, starting from the top.

---

## 22. Suggested 2-hour teaching session (from the PRD, ready to run)

1. **Metric-first exercise** (10 min) — ask "what metric would you use?" before showing
   anyone the answer; reveal the cost asymmetry (§1) only after they guess.
2. **Accuracy trap** (10 min) — show `reports/baselines.csv`: 98.5% accuracy, 0 failures
   caught.
3. **Splits and leakage hunt** (25 min) — show the random-split-vs-time-split PR-AUC gap
   (0.42 vs 0.188, §7) live; ask students to find leakage risks in the raw column list before
   revealing the leakage checklist (PRD §7.3).
4. **Imbalance and regularisation** (30 min) — walk `model_comparison.csv` row by row;
   predict winners before revealing.
5. **Threshold and cost** (20 min) — live-drag the what-if slider on the running dashboard;
   have students find the lowest-cost threshold themselves before showing the frozen 0.1508.
6. **Production, drift and rollout** (15 min) — show the live API docs (`/docs`), the Drift
   Monitor page's red "retrain" banner, and the rollout plan.
7. **Wrap-up** (10 min) — recap the end-to-end diagram in §0.

---

## 23. Glossary

| Term | Meaning |
|---|---|
| SMART | Self-Monitoring, Analysis and Reporting Technology — built-in drive health counters |
| PSI | Population Stability Index — how much a feature's distribution has shifted vs. training |
| Purge gap | Rows removed near a split boundary because their label depends on future data that belongs to the next split |
| PR-AUC | Area under the Precision-Recall curve — the preferred ranking metric when positives are rare |
| ROC-AUC | Area under the Receiver Operating Characteristic curve — threshold-free, but can look misleadingly good under heavy imbalance |
| Threshold | The cutoff risk-score value above which a drive is "flagged" |
| Alert budget (K) | Max drives/day a team can realistically act on — caps the replacement list length |
| Leakage | Any way future/held-out information secretly influences training or a decision made before it |
| Shadow mode / canary | Pre-rollout stages: run silently alongside the live model, then apply to a small subset, before a full switch |
| Function calling / tool calling | Letting an LLM request a specific, developer-defined function be run (with arguments it proposes) and feeding the result back to it, instead of the LLM answering from memory alone |
| Grounding | Basing an LLM's factual claims on real retrieved/tool-returned data rather than its training-time knowledge |
| Hallucination | An LLM stating something confident-sounding but false or unsupported by any real data source |
| Fallback (LLM) | Degrading to a non-LLM system when the LLM service is unavailable, instead of failing outright |
