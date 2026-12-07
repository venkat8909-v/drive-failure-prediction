# PRD — Hard-Drive Failure Early-Warning System

**Project:** Predictive maintenance on Backblaze Drive Stats data **Version:** 0.7 (draft for review) · **Delivery model:** Agentic SDLC (PRD → AI prompts → AI-assisted development → AI-assisted code review)

---

## 1. Purpose

Build, the way an industry ML team would, a system that flags hard drives likely to fail soon so they can be replaced before data is at risk. The project applies core production-ML practice on real data: metric choice from the confusion matrix, train/validation/test discipline, leakage prevention, imbalance handling, regularisation, algorithm selection, and production thinking (serving, drift, rollout).

## 2. Problem Statement

A data centre runs hundreds of thousands of drives. A drive that fails unannounced forces an emergency rebuild, risks data loss and degrades service. Replacing every drive early is wasteful. The team needs a daily ranked list of drives most likely to fail within the next **30 days**, short enough for engineers to act on.

**Business framing:**

- Missed failure (False Negative) = expensive: emergency rebuild, risk of data loss.
- False alarm (False Positive) = cheaper: one proactive swap, but alert fatigue if too frequent.
- Failures are extremely rare (well below 1% of drive-days), so accuracy is meaningless.

## 3. Goals and Non-Goals

**Goals**

1. Predict, for each drive on each day, whether it will fail within 30 days.
2. Choose and justify the primary metric from the confusion matrix and a cost model, not from accuracy.
3. Demonstrate leak-free train / validation / test discipline using a strict time-based split with a purge gap.
4. Compare interpretable and ensemble models and justify the choice against business constraints.
5. Produce a nightly batch scoring output (ranked replacement list) plus a monitoring and rollout plan.
6. Be reproducible end to end so anyone can rerun and modify it.
7. Serve the model through a REST API (FastAPI) and an interactive dashboard (Streamlit), as a local demonstration of batch and online serving.

**Non-goals**

- Production-grade serving. The API and dashboard are local demonstrations: no authentication, no database, no cloud deployment.
- Deep learning or remaining-useful-life regression.
- Running in a real data centre. Shadow/canary and drift are designed and simulated, not deployed.
- Beating published research benchmarks.
- Generative/LLM-based assistants — out of scope of this core PRD. See the separate addendum PRDs for the rule-based chatbot (`chatbot/`) and the Gemini-based Gen AI chatbot (`genai_chatbot/`, see the LLD §7a).

## 4. Users and Stakeholders

| Persona | Need |
| --- | --- |
| Data-centre reliability engineer (primary) | A short, ranked daily list of drives to replace, with a reason per drive, viewed in a dashboard |
| ML engineer (owner) | Reproducible pipeline, tracked experiments, monitoring |
| Mentor | A project that exercises the ML concepts and can be taught in a practical session |
| Students | A realistic codebase they can run, break and fix |

## 5. Data

**Source:** Backblaze Drive Stats, public and free. Quarterly ZIPs of daily CSVs, one row per drive per day. The listing currently runs through 2026 Q2.

**Local copy (already downloaded and extracted):** four quarters, one folder per quarter (for example `data_Q4_2025`), each holding about 91–92 daily CSVs named `YYYY-MM-DD.csv`. A quarter is about 11.3 GB on disk (about 127 MB per daily file), so the raw data is about 45 GB in total.

**Schema (observed in the files):**

| Group | Columns |
| --- | --- |
| Identity | `date`, `serial_number`, `model`, `capacity_bytes` |
| Target | `failure` (1 on the drive's last day, otherwise 0) |
| Location | `datacenter`, `cluster_id`, `vault_id`, `pod_id`, `pod_slot_num` |
| Format flag | `is_legacy_format` |
| SMART | about 180 columns of `smart_<id>_normalized` and `smart_<id>_raw` |

**Drive types:** the data contains both hard drives (HDD) and SSDs, for example the Crucial-style SSD model `CT250MX500SSD1` seen in the sample rows. SMART attributes differ in meaning and availability between HDDs and SSDs, and the two fail differently. Therefore HDDs and SSDs are **never pooled in one model**. The main project targets high-volume HDD models; SSDs are an optional extension with their own model.

**Sparse SMART columns:** each drive model reports only a subset of the SMART attributes, so for any one model most SMART columns are empty. Feature columns are selected per drive model, dropping those that are mostly null for that model.

**Data handling rules:**

- Read the CSVs only with code (DuckDB or pandas), never by opening and saving them in Excel. Excel rounds large numbers such as `capacity_bytes` and can corrupt serial numbers that look like exponents.
- Parse `date` with the explicit format `YYYY-MM-DD` (or take it from the file name). Spreadsheet views show it as `DD-MM-YYYY`, and unformatted parsing can swap day and month.
- Read `serial_number` and `model` as strings and `capacity_bytes` as a 64-bit integer.
- Never load all 45 GB into memory. Read only the needed columns, process file by file or query with DuckDB, and write the filtered result to Parquet. **Terms:** cite Backblaze as the source; you are responsible for your use; do not resell the data itself. Include the citation in the README and in every notebook.

**Quarters used (default, adjustable):**

| Quarter | Role |
| --- | --- |
| 2025 Q3 | Train |
| 2025 Q4 | Validation (threshold, λ and hyperparameter tuning) |
| 2026 Q1 | Test (evaluated once, at the very end) |
| 2026 Q2 | Optional: drift demo and label lookahead for the end of Q1 |

**Scope control:** restrict to 1–2 high-volume HDD models (selected in the data-profiling step, see Open Questions). Keep all drives that fail and a sample of healthy drives, sampled by drive, not by row.

**Schema caution:** the SMART column set can differ between quarters, so ingestion must align columns explicitly and fail loudly on unexpected changes.

**Label definition:** `label_30d = 1` if the drive's failure date is within 30 days after the snapshot date, else 0. Rows in the final 30 days of the data window are dropped unless the following quarter is loaded. Rows on or after the failure date are excluded.

## 6. Functional Requirements

| ID | Requirement |
| --- | --- |
| FR-1 | **Ingestion:** read the daily CSVs for the chosen quarters with explicit dtypes and date format, align schema, filter to the selected drive models (HDD or SSD, never pooled), sample healthy drives, write a compact Parquet file. |
| FR-2 | **Data quality and profiling:** per quarter and per drive model, report drive count, drive-days, failure count, and the null rate of every SMART column; also report duplicates and schema drift between quarters. The output drives the choice of drive models. |
| FR-3 | **Labelling:** build `label_30d` per the rule above, with unit tests on edge cases (failure day, final 30 days). |
| FR-4 | **Feature engineering:** rolling 7/14-day change in key SMART attributes, days since first non-zero error counter, deviation from the drive model's average, drive age (power-on hours). |
| FR-5 | **Splitting:** time-based split by quarter with a purge gap of `horizon_days` at the end of the train and validation periods. A drive may appear in several splits (it is scored again later, as in real use); the number of such drives is logged, and a separate check evaluates only drives never seen in training. |
| FR-6 | **Preprocessing:** imputers, scalers and encoders fitted on train only, wrapped in a pipeline so validation and test are only transformed. |
| FR-7 | **Baselines:** a "never fails" model to show the accuracy trap, and a simple threshold rule on a SMART attribute. |
| FR-8 | **Models:** Logistic Regression (L1 and L2), Random Forest (bagging), XGBoost (boosting). |
| FR-9 | **Imbalance:** compare `class_weight`, SMOTE and undersampling, in that order of preference, applied to training data only. |
| FR-10 | **Tuning:** random search (optionally Bayesian) on validation data, with time-aware expanding-window CV on train, with a purge gap between the training and validation chunks of each fold. |
| FR-11 | **Evaluation:** confusion matrix, precision, recall, F1, ROC-AUC and PR-AUC on validation; final report once on test. |
| FR-12 | **Threshold selection:** pick the threshold from a cost model and an alert budget on validation, then freeze it before test. |
| FR-13 | **Batch scoring:** a nightly script outputs the top-K highest-risk drives with scores and top contributing features. |
| FR-14 | **Experiment tracking:** log parameters, metrics and artefacts for each run (MLflow). |
| FR-15 | **Monitoring design:** compute PSI per key feature and the weekly mean predicted probability, with a drift alert at PSI > 0.2. |
| FR-16 | **Rollout design:** document shadow mode, then canary, then full rollout, and the rollback plan. |
| FR-17 | **Location-feature ablation:** train with and without `datacenter`, `cluster_id`, `vault_id`, `pod_id` and `pod_slot_num`, compare validation results, and decide whether to keep them. Check generalisation to vaults not seen in training. |
| FR-18 | **Per-model feature selection:** for each selected drive model, keep only SMART columns with an acceptable null rate, and document the list. |
| FR-19 | **REST API (FastAPI):** endpoints `GET /health`, `GET /model-info` (model, threshold, training period), `GET /replacement-list?date=&top_k=`, `POST /score` (score one drive from its recent snapshots), `GET /drives/{serial_number}/history?days=`, `GET /performance` (validation and test metrics) and `GET /drift-status`. |
| FR-20 | **API quality:** Pydantic request/response schemas, clear 4xx errors for invalid input or unknown drives, model and threshold loaded once at startup, and feature logic reused from `src/features.py` and `src/score.py` (never reimplemented) to avoid training-serving skew. |
| FR-21 | **Dashboard (Streamlit):** four pages: today's replacement list; drive detail with SMART trends and top contributing features; model performance (confusion matrix, PR curve, and a what-if threshold slider showing precision, recall and cost on validation data); drift monitor (PSI and alert status). |
| FR-22 | **Local run:** the API and dashboard start with one command each, the dashboard reads data only through the API, and it shows a clear message when the API is not running. |
| FR-23 | **Exploratory data analysis (train period only):** class balance over time, missingness by label, distributions (skew, outliers), failing vs healthy comparison, SMART trends before failure, correlation between features, single-feature association with the label, a leakage scan, and positive rate by location and drive age. Output is a findings file (`reports/eda/eda_findings.md`) with a list of decisions for cleaning and features. |
| FR-24 | **Train-only cleaning:** a pipeline step that drops constant and highly correlated columns, clips outliers at train percentiles and log-transforms heavy-tailed counts, with all rules learned from training data only (so cross-validation refits it per fold). |

## 7. ML Requirements

### 7.0 Data analysis and preprocessing

- **Profiling (before choosing models):** failures, drive-days and SMART null rates per drive model and quarter (FR-2).
- **EDA (after labelling, before features):** performed on the train period only, so that no decision is influenced by validation or test data (FR-23).
- **Cleaning and preprocessing:** type fixing and de-duplication at ingestion (FR-1); constant and duplicate-information columns, outlier clipping and log transforms in a train-only pipeline step (FR-24); median imputation with missing indicators and scaling for linear models (FR-6).
- Every cleaning or preprocessing decision is justified by a finding in the EDA report.

### 7.1 Metric decision

- Build the confusion matrix on validation for every candidate.
- **Primary: Recall**, because a missed failure (FN) is the costly error. **Co-primary: PR-AUC**, because the positive class is very rare and ROC-AUC will look flattering.
- **Guardrail: Precision** (or alerts per day), because too many false alarms will make engineers ignore the tool.
- **Reported alongside:** F1, ROC-AUC (for model comparison across thresholds), and accuracy only to show why it is useless here.
- **Operational metric:** recall within an alert budget, for example "of all failures, what fraction appear in the daily top-K list?"
- The metric and the reasoning behind it are written down **before** any model is trained.

### 7.2 Cost model (illustrative, to be set by the mentor)

Assume a missed failure costs ₹50,000 (emergency rebuild and risk) and a false alarm costs ₹2,000 (an early swap). The threshold is the one that minimises total expected cost on validation, subject to the alert budget. These numbers are placeholders for teaching and should be stated as assumptions.

### 7.3 Splits and leakage

- Train → validation → test strictly in time order, with a purge gap of `horizon_days` (the labels of the last 30 days of a period use failures from the next period).
- The same drive can appear in several splits. This is realistic, because in production the model scores drives it has already seen. To measure generalisation to new drives, also report results on validation drives never seen in training. A random row-level split is run once, only to show how much it inflates scores.
- Test is touched once, at the end.
- Leakage checklist (enforced in code review): no features computed from after the snapshot date; no SMART columns that only change at or after failure; purge gap present between periods; scalers, imputers and SMOTE fitted on train only; labels never present in features; location columns reviewed for proxy effects (for example a vault that holds one old batch of drives); `is_legacy_format` checked so it does not act as a stand-in for drive age or label.

### 7.4 Overfitting and cross-validation

- Report the train vs validation gap for each model.
- Use time-aware expanding-window CV with a purge gap on the training period. Report mean ± standard deviation of the fold scores, and treat a large spread as instability.

### 7.5 Regularisation

- Logistic Regression with L1 to identify which SMART attributes survive, and with L2 for stability under correlated features. Tune C (= 1/λ) by validation or CV.
- Tree models: control `max_depth`, `min_samples_leaf`, `n_estimators`, learning rate and `subsample`.
- Deliverable: a short note comparing the attributes selected by L1 against domain knowledge.

### 7.6 Algorithm selection

| Factor | Decision |
| --- | --- |
| Data size and type | Large, structured, tabular → gradient boosting is the expected strong performer |
| Interpretability | Engineers want a reason per drive → Logistic Regression baseline and feature importances for trees |
| Latency | Nightly batch → no tight latency limit, so a heavier model is fine |
| Training cost | Modest sample, so retraining is cheap |

The final choice is justified by validation results and these factors, not by accuracy.

## 8. System Requirements

### 8.1 Hardware (development machine)

| Resource | Minimum | Recommended |
| --- | --- | --- |
| CPU | 4 cores | 8 cores or more |
| RAM | 8 GB (works only with strict sampling and chunked reads) | 16 GB or more |
| Free disk | 50 GB | 100 GB SSD |
| GPU | Not required | Not required |

**Disk planning:** each quarter is about 1–2 GB zipped and about 11–12 GB unzipped. The four extracted quarters are about 45 GB, plus the ZIP files if kept (delete them after extraction to save space). Put the raw data on a fast local drive and keep it read-only. The processed Parquet file should be a few hundred MB.

### 8.2 Operating system

Windows 10/11, macOS, or a current Ubuntu LTS. Windows users should use a virtual environment and short file paths.

### 8.3 Software

| Category | Requirement |
| --- | --- |
| Language | Python 3.10 or newer |
| Environment | `venv` or Conda, with dependencies pinned in `requirements.txt` |
| Data | pandas, numpy, pyarrow (Parquet), scipy, DuckDB (recommended for querying the raw CSVs without loading them into memory) |
| ML | scikit-learn, xgboost, imbalanced-learn |
| Tracking | MLflow |
| Visualisation | matplotlib (plus seaborn or plotly if preferred) |
| Notebooks and quality | Jupyter or JupyterLab, pytest, ruff or flake8 |
| Serving and UI | FastAPI, uvicorn, pydantic, httpx, Streamlit |
| Optional | optuna (Bayesian tuning), evidently (drift reports), Docker, Airflow |
| Version control | Git and a GitHub repository |
| Editor | VS Code (or equivalent) |

Use recent stable releases of all libraries and record the exact versions used in `requirements.txt` for reproducibility.

### 8.4 Accounts and access

- GitHub account, with GitHub Copilot enabled for development.
- Access to at least two AI assistants (for example Claude and ChatGPT), one to generate and a different one to review.
- Internet access to download the dataset (several GB in total).

### 8.5 Project structure (target)

```text
drive-failure-prediction/
├── config.yaml
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   ├── raw/                 # read-only; or a pointer to the extracted quarter folders
│   └── processed/           # Parquet per quarter
├── src/
│   ├── config.py            # loads and validates config.yaml
│   ├── profile.py           # DuckDB profiling of raw CSVs
│   ├── ingest.py            # filter models, sample drives, write Parquet
│   ├── labels.py            # 30-day failure label
│   ├── eda.py               # exploratory analysis on train data
│   ├── split.py             # time-based splits with purge gap, CV folds
│   ├── features.py          # feature engineering and preprocessing pipeline
│   ├── evaluate.py          # metrics, confusion matrix, plots, baselines
│   ├── train.py             # models, imbalance strategies, regularisation
│   ├── tune.py              # hyperparameter search with time-aware CV
│   ├── threshold.py         # cost model, threshold, final test evaluation
│   ├── ablation.py          # location-feature experiments
│   ├── score.py             # nightly batch scoring
│   └── monitor.py           # PSI drift and performance monitoring
├── app/
│   ├── api/
│   │   ├── main.py          # FastAPI app and endpoints
│   │   ├── schemas.py       # Pydantic request/response models
│   │   └── service.py       # loads model once; wraps src/score.py
│   └── ui/
│       ├── streamlit_app.py # home page
│       └── pages/           # replacement list, drive detail, performance, drift
├── tests/                   # one test file per module in src/ and app/
├── notebooks/               # EDA, model comparison, exercises
├── models/                  # saved pipeline, model and frozen threshold
├── reports/
│   ├── profile/             # profiling CSVs
│   ├── eda/                 # EDA figures and eda_findings.md
│   ├── figures/             # ROC, PR, confusion matrix, cost curves
│   └── daily_replacement_list_<date>.csv
└── mlruns/                  # MLflow tracking (git-ignored)
```

## 9. Success Criteria

Targets are provisional and are fixed after the baseline run.

- The "never fails" baseline is shown to score above 99% accuracy with zero failures caught.
- The selected model clearly beats the baseline and the simple rule on PR-AUC and on recall within the alert budget, on validation.
- The test-set result is within a small, stated margin of the validation result, which shows no hidden leakage or overfitting.
- A random-split run is shown to be noticeably more optimistic than the time-based split, and the reason is explained.
- A new user can rerun the pipeline from a clean environment using the README.
- The API returns the same scores as the batch script for the same drives, and the dashboard runs locally with two commands.

## 10. Non-Functional Requirements

- **Reproducibility:** fixed random seeds, pinned dependencies, deterministic splits.
- **Performance:** ingestion handles multiple quarters on a laptop through sampling and Parquet. Batch scoring finishes in minutes. The API scores one drive in under a second on a laptop.
- **Maintainability:** modular code, type hints, unit tests for labelling and splitting.
- **Explainability:** per-drive top contributing features in the scoring output.

## 11. System Design (summary)

Source CSVs → ingestion and cleaning (Pandas/Parquet) → feature pipeline → training and tuning (scikit-learn, XGBoost, imbalanced-learn) → experiment tracking and model registry (MLflow) → nightly batch scoring job → ranked replacement report → monitoring (PSI, mean predicted probability, recall on drives with known outcomes). A shadow-mode comparison against the previous model is run before any promotion, followed by a canary. The previous model stays available for immediate rollback. A weekly retrain, or a retrain triggered by drift, is documented but not automated.

**Serving paths:** the **batch path** (`score.py`) scores all drives nightly and writes the ranked list. The **online path** is a FastAPI service that loads the saved pipeline, model and threshold once and exposes them over REST. A Streamlit dashboard calls only the API. Both paths use the same feature code. `POST /score` must receive the drive's recent snapshots (about 14 days), because the features use rolling history. This is the practical difficulty of online serving, and it is the reason training-serving skew has to be tested.

## 12. Agentic SDLC Plan

| Stage | Output | AI tool role | Human gate |
| --- | --- | --- | --- |
| 1. PRD | This document | Claude/ChatGPT to critique and refine | Mentor approves scope and metric |
| 2. Prompt pack | One prompt per module (ingest, labels, features, split, train, evaluate, score, monitor), each with context, constraints and acceptance tests | Claude/ChatGPT to draft the prompts | Mentor reviews prompts before use |
| 3. Development | Code, tests and README | GitHub Copilot or Claude generates each module from its prompt | Run tests, inspect outputs, check against the leakage checklist |
| 4. Code review | Review report per module | A second AI tool reviews with a fixed checklist (leakage, split, metric, regularisation, reproducibility) | Human fixes and signs off |
| 5. Teaching | Session plan and exercise sheet with a planted bug | Optional drafting help | Mentor rehearses |

Rule: AI output is a draft. Every module must pass its tests and a human read before the next prompt is used.

## 13. Risks and Mitigations

| Risk | Mitigation |
| --- | --- |
| Label leakage through the 30-day shift or post-failure features | Unit tests, a dedicated review checklist, and a planted-bug exercise |
| Label overlap across a split boundary | Purge gap of `horizon_days`, and a test that checks the gap |
| Optimistic results because drives were seen in training | Report validation results on never-seen drives as well |
| Schema drift between quarters | Explicit column alignment and loud failures |
| Dataset too large for laptops | Model filter, healthy-drive sampling, Parquet, DuckDB or file-by-file reads |
| HDDs and SSDs pooled in one model | Filter by drive type and model at ingestion; train separate models |
| Most SMART columns empty for a given model | Per-model feature selection (FR-18) and null-rate report (FR-2) |
| CSVs corrupted by opening and saving in Excel | Read-only raw folder, code-only access, checksum or row-count check |
| Day/month swapped when parsing dates | Explicit `YYYY-MM-DD` format and a test comparing `date` with the file name |
| Location columns acting as proxies or failing on new vaults | Ablation (FR-17) and a check on unseen vaults |
| Training-serving skew (API features differ from training features) | Reuse `src/features.py` in the API, and a test that `/score` equals batch scoring for the same drive |
| API called with too little history for rolling features | Schema validation requires the minimum number of snapshots and returns a clear error |
| Too few failures for a model after filtering | Choose models by failure count, and report counts per split |
| SMOTE creating unrealistic samples | Compare against `class_weight` and report both |
| Over-trusting AI-generated code | Tests, a second-tool review, and a human gate at every stage |
| Alert fatigue | An explicit alert budget and a precision guardrail |

## 14. Milestones

| # | Milestone | Done when |
| --- | --- | --- |
| M1 | Data profiling and model selection | Per-model failure counts, drive-days and SMART null rates are known for each quarter, and the drive models are chosen |
| M2 | Ingestion and labelling | Parquet file produced, label tests pass |
| M3 | EDA on train data | `eda_findings.md` written, every leakage flag explained or removed |
| M4 | Features and splits | No-future-leakage test passes, purge gap verified, features documented |
| M5 | Baselines and the accuracy trap | Baseline results recorded |
| M6 | Models, imbalance and regularisation | Comparison table logged in MLflow |
| M7 | Threshold, cost and test evaluation | Threshold frozen, test run once |
| M8 | Batch scoring, monitoring and rollout design | Sample report and drift check produced |
| M9 | API and dashboard | API tests pass, `/score` matches batch scoring, Streamlit pages run locally |
| M10 | Teaching pack | Session plan and exercise sheet ready |

**Practical session (2 hours), suggested flow:** metric-first exercise (10 min) → accuracy trap (10) → splits and leakage hunt (25) → imbalance and regularisation (30) → threshold and cost (20) → production, drift and rollout discussion with an API and dashboard demo (15) → wrap-up (10).

## 15. Concept Coverage

| Concept | Where applied |
| --- | --- |
| Accuracy trap | FR-7, §7.1 |
| Confusion matrix, precision, recall, F1, ROC-AUC, PR-AUC | FR-11, §7.1 |
| Threshold tuning and cost | FR-12, §7.2 |
| Train/validation/test split and leakage | FR-5, FR-6, §7.3 |
| Overfitting and bias–variance | §7.4 |
| Cross-validation | FR-10, §7.4 |
| Regularisation (L1/L2) | §7.5 |
| Parameters vs hyperparameters, tuning | FR-10 |
| Feature selection and ablation | FR-17, FR-18 |
| Exploratory data analysis, outliers, skew, correlation | FR-23, §7.0 |
| Preprocessing: imputation, scaling, train-only cleaning | FR-6, FR-24 |
| Class imbalance | FR-9 |
| Algorithm selection | §7.6 |
| Bagging vs boosting | FR-8 |
| Batch vs online serving, training-serving skew | §11, FR-19 to FR-22 |
| Shadow mode, canary and rollback | FR-16 |
| Data and concept drift | FR-15 |

## 16. Open Questions

1. Which 1–2 drive models to use? Default: the HDD models with the most failures in the chosen quarters, decided in M1. Is an SSD model wanted as an extension?
2. Final cost figures for a missed failure and a false alarm. Placeholders are used until set.
3. Alert budget K per day (default: set so a team could reasonably inspect the list).
4. Whether to include 2026 Q2 for the drift demo.
5. Whether to package the API and dashboard with Docker.
6. Whether to keep the location columns in the final model, decided by the ablation in FR-17.

*Data source: Backblaze Drive Stats (backblaze.com/drivestats). Cite Backblaze in all outputs.*