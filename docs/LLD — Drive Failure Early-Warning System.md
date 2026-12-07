# Low-Level Design (LLD) — Hard-Drive Failure Early-Warning System

Companion to the [HLD](HLD%20—%20Drive%20Failure%20Early-Warning%20System.md). This document describes modules, interfaces, data structures and algorithms.

## 1. Repository layout

```
config.yaml            project-wide configuration
src/                   ML pipeline modules (run as python -m src.<module>)
app/api/               FastAPI service (main, schemas, service)
app/ui/                Streamlit dashboard (home + 4 pages, api_client)
chatbot/               standalone intent chatbot (own venv/requirements)
genai_chatbot/          Gemini-based Gen AI chatbot + dashboard narration (own venv/requirements)
tests/                 pytest suite
data/raw|processed     inputs / intermediate Parquet
models/                model_bundle.joblib
reports/               metrics, EDA, daily lists, drift, rollout plan
mlruns/                MLflow tracking store
```

## 2. Configuration (`config.yaml`, `src/config.py`)

| Key | Value / meaning |
| --- | --- |
| `quarters.<key>.{path,role}` | `q3_2025` train, `q4_2025` validation, `q1_2026` test, `q2_2026` drift |
| `paths.{processed,reports,models}` | Output directories |
| `horizon_days` | 30 |
| `seed` | 42 |
| `selected_models`, `active_model` | `TOSHIBA MG08ACA16TEY` (written after profiling) |
| `ssd_model_patterns` | `["SSD"]` – used to classify SSD vs HDD |
| `healthy_sample_fraction` | 0.10 |
| `max_null_rate` | 0.5 (SMART column kept if null rate below) |
| `min_drive_days`, `min_failures` | 1000 / 50 candidate filters |
| `alert_budget_k` | 50 alerts/day |
| `cost_missed_failure`, `cost_false_alarm` | 50000 / 2000 |
| `psi_threshold` | 0.2 |
| `api_url` | `http://localhost:8000` |
| `cleaning.{corr_threshold,skew_threshold,clip_percentiles}` | 0.95 / 2.0 / [0.1, 99.9] |

`load_config(path="config.yaml") -> dict` validates required top-level keys and that exactly one quarter has each of the roles train, validation, test.

## 3. Data model

### 3.1 Raw input
Daily Backblaze CSVs per quarter folder. Identity columns: `date`, `serial_number`, `model`, `capacity_bytes`, `failure`, plus `smart_<n>_raw` / `smart_<n>_normalized` columns, and optional location fields (`datacenter`, `vault_id`, `pod_id`, `slot_num`, `is_legacy_format`).

### 3.2 Intermediate artifacts

| File | Producer | Content |
| --- | --- | --- |
| `data/processed/{quarter}.parquet` | ingest | Filtered rows for active model, selected drives, deduplicated on (date, serial) |
| `reports/feature_columns_{model}.json` | ingest | SMART columns retained |
| `reports/ingestion_report.json` | ingest | Row/drive counts |
| `data/processed/labelled.parquet` | labels | Quarters concatenated + `label` column |
| `data/processed/features.parquet` | features | Feature table |
| `reports/model_comparison.csv`, `l1_selected_features.csv`, `tree_depth_gap.csv` | train | Comparison and regularisation results |
| `models/model_bundle.joblib` | tune / threshold | `{pipeline, feature_cols, model_name, strategy, params, threshold, ...}` |
| `reports/threshold.json`, `validation_scores.parquet`, `test_results.json` | threshold | Threshold choice, validation scores, test metrics |
| `reports/ablation_results.csv`, `ablation_importance.csv` | ablation | Ablation tables |
| `reports/monitoring_report.csv`, `drift_status.json`, `rollout_plan.md` | monitor | PSI table, status+reason, plan |
| `reports/daily_replacement_list_{date}.csv` | score | Ranked alerts |

## 4. ML pipeline modules

### 4.1 `src/profile.py`
- `read_quarter_sql(folder) -> str` – DuckDB `read_csv` fragment with explicit identity types and filename tracking.
- `classify_drive_type(model, cfg) -> "SSD"|"HDD"`.
- `profile_models(cfg)` – drives, drive-days, failures, common capacity per quarter/model.
- `smart_null_rates(cfg)` – one grouped query per quarter (not per model) for speed.
- `quality_report(cfg)` – duplicate (date, serial), filename/date mismatch, non-positive capacity, schema drift.
- `rank_candidates(models_df, cfg)` – HDD only, ranked by train+validation failures, flagged below `min_failures`.
- Output: `reports/profile/*.csv`.

### 4.2 `src/ingest.py`
- `select_drives(cfg) -> set[str]` – all drives that ever fail plus deterministic MD5-seeded `healthy_sample_fraction` sample of healthy drives.
- `load_quarter(cfg, quarter_key, keep_serials) -> DataFrame` – filter, dedupe, type, sort.
- `select_feature_columns(train_df, max_null_rate) -> list[str]` – train-only column selection (drops all-null columns such as smart_187/188/197 for the active model).

### 4.3 `src/labels.py`
`add_label(df, horizon_days=30) -> (df, summary)`:

```
label = 1  if drive has a recorded failure at date F with  0 < F - row_date <= horizon
label = 0  otherwise
drop rows on/after the failure day
drop rows of non-failing drives within the last `horizon` days of the window (label unknown)
```

### 4.4 `src/eda.py`
Train-period only. Functions: `load_train`, `overview`, `class_balance_over_time`, `missingness_report`, `distribution_summary`, `compare_failing_vs_healthy`, `trend_before_failure`, `correlation_report` (Spearman), `target_association` (single-feature ROC/PR-AUC), `leakage_scan`, `group_analysis`, `write_findings` -> `reports/eda/*`.

### 4.5 `src/features.py`

| Function / class | Behaviour |
| --- | --- |
| `add_history_features(df)` | Exact 7/14-day differences of key SMART attributes; days-since-first-nonzero. Uses only past rows. |
| `add_context_features(df)` | Same-day deviation from model peers, drive age, power-on days. |
| `build_feature_table(df)` | Categorical encoding + history + context features. |
| `get_feature_columns(df, use_location=True)` | Numeric/bool columns excluding identifiers, target, and optionally location. |
| `TrainOnlyCleaner` | `fit`: learns constant-column drops, correlated-column drops (`corr_threshold`), clip bounds (`clip_percentiles`), log-transform columns (`skew_threshold`). `transform`: applies learned rules. Also `get_feature_names_out()`, `to_dict()`. |
| `build_preprocessor(feature_cols, scale, cfg)` | Column selector → `TrainOnlyCleaner` → `SimpleImputer(median, add_indicator=True)` → optional `StandardScaler`. |

Note: `coef_`/importances are sized to post-preprocessing features (cleaner output + missing indicators), not raw `feature_cols`; names must be rebuilt with `str(c)` wrappers.

### 4.6 `src/split.py`
- `assign_splits(df, cfg) -> dict[train, validation, test, (drift)]` – by quarter role; last `horizon_days` removed from train and validation.
- `check_splits(splits, cfg)` – asserts strict date ordering and gap ≥ horizon.
- `make_cv_folds(train_df, n_folds=4, horizon_days=30)` – expanding-window folds with purge; folds with empty train after purge are skipped.
- `unseen_drive_subset(train_df, eval_df)`.
- `random_split_wrong(df, test_size, seed)` – deliberately leaky comparison.

### 4.7 `src/evaluate.py`
`confusion_values`, `compute_metrics` (accuracy, precision, recall, F1, ROC-AUC, PR-AUC, counts), `recall_at_top_k_per_day`, `alerts_per_day`, plot helpers, `never_fails_baseline`, `rule_baseline` (SMART 5 or 197 raw > 0). Output `reports/baselines.csv`.

### 4.8 `src/train.py`
- `get_model(name, params)`: `lr_l1`, `lr_l2` (logistic regression, saga), `rf`, `xgb`; seed 42.
- `build_pipeline(model_name, strategy, feature_cols, params, cfg)`: flattened steps (preprocessor steps are spliced into the outer imblearn `Pipeline`; nested pipelines are not allowed) + optional sampler + estimator.
- Strategies: `none`, `class_weight`, `smote` (`_CappedSMOTE`, 500k row cap), `undersample` (`_SafeRandomUnderSampler`, target 0.1, no-op if ratio already met).
- `run_comparison(cfg)`: 4 models × 4 strategies; metrics on validation: PR-AUC, recall, precision, top-K recall, overfit gap; logged to MLflow (`serialization_format="pickle"`, `name="model"`).
- `regularisation_study(cfg)`: C ∈ 7 log-spaced values 1e-4…1e2 for L1/L2; tree depths 3/6/12; L1 non-zero counts and depth gaps.

### 4.9 `src/tune.py`
- `_sample_params(model_name, rng)` – independent draws from fixed discrete spaces.
- `tune_best(cfg, n_iter=20)` – picks best model/strategy by validation PR-AUC from `model_comparison.csv`; random search with 4 purged expanding folds; selection by mean CV PR-AUC; std > 0.1 flagged unstable; refit on full train; validation check; saves bundle with `threshold=None`.
- Current winner: RandomForest, undersample, `max_depth=6`, `min_samples_leaf=10`, `n_estimators=100`.

### 4.10 `src/threshold.py`
- `choose_threshold(y_true, y_score, dates, cfg)`:
  1. Sweep 200 thresholds in [0, 1].
  2. Cost = `FN·cost_missed_failure + FP·cost_false_alarm`.
  3. Keep thresholds with mean daily alerts ≤ `alert_budget_k` (fallback: all thresholds).
  4. Return argmin cost.
- `freeze_threshold(cfg)` – scores validation, writes threshold into bundle (currently 0.1508).
- `final_test(cfg, force=False)` – refuses a second run unless `--force`; also reports wrong-random-split PR-AUC to show leakage inflation.
- CLI: `python -m src.threshold --step freeze|test [--force]`.

### 4.11 `src/ablation.py`
`run_ablation(cfg)`: variants = with location / without location / without location + legacy / unseen drives & vaults; permutation importance (5 repeats, average precision); ΔPR-AUC ≥ 0.01 considered meaningful. MLflow metrics logged.

### 4.12 `src/monitor.py`

```
psi(ref, cur, bins=10) = Σ (p_cur - p_ref) · ln(p_cur / p_ref)
  bins from reference quantiles; proportions + 1e-6
```

- `feature_drift(reference_df, current_df, feature_cols)` – PSI per feature.
- `weekly_summary(scored_df)` – mean risk, alert rate; precision/recall when labels exist.
- `drift_status(drift_table, weekly_df, validation_recall=None)`:

| Condition | Status |
| --- | --- |
| ≥ 3 features with PSI > `psi_threshold`, or weekly recall > 30% below validation recall | `retrain` |
| 1–2 features flagged | `warning` |
| otherwise | `stable` |

Writes `monitoring_report.csv`, `drift_status.json` (`status`, `reason`), `rollout_plan.md`, PSI plot.

**State diagram — `drift_status` transitions:**

```mermaid
stateDiagram-v2
    [*] --> stable
    stable --> warning: 1-2 features PSI > psi_threshold
    stable --> retrain: >=3 features PSI > psi_threshold\nor weekly recall >30% below validation
    warning --> stable: PSI back under threshold
    warning --> retrain: >=3 features PSI > psi_threshold\nor weekly recall >30% below validation
    retrain --> stable: after retrain + refreeze threshold (rollout_plan.md)
```

### 4.13 `src/score.py`
- `load_bundle(cfg)` – requires a frozen threshold.
- `score_snapshots(feature_df, bundle) -> DataFrame` – `risk`, `flagged = risk >= threshold`.
- `top_contributors(pipeline, row, n=3)` – SHAP TreeExplainer for RF/XGB (handles 3-D output by slicing `[0,:,1]`); `|coef × value|` for linear models.
- `build_daily_list(snapshots_df, cfg)` – validates model and columns; drops drives with < 15 dates; builds features; scores each drive's latest row; sorts and takes top `alert_budget_k`; adds location and contributors.
- CLI: `python -m src.score --input <file|dir> [--date YYYY-MM-DD]`.

### 4.14 Class diagram — feature pipeline composition

```mermaid
classDiagram
    class Pipeline {
        +steps: list
        +fit(X, y)
        +predict_proba(X)
    }
    class TrainOnlyCleaner {
        +corr_threshold: float
        +skew_threshold: float
        +clip_percentiles: tuple
        +fit(X, y)
        +transform(X) DataFrame
        +get_feature_names_out() list
        +to_dict() dict
    }
    class SimpleImputer {
        +strategy: "median"
        +add_indicator: bool
    }
    class StandardScaler {
        <<optional>>
    }
    class Estimator {
        <<interface>>
        +fit(X, y)
        +predict_proba(X)
    }
    class RandomForestClassifier
    class LogisticRegression
    class XGBClassifier
    class Sampler {
        <<interface>>
        +fit_resample(X, y)
    }
    class _SafeRandomUnderSampler
    class _CappedSMOTE
    Pipeline --> TrainOnlyCleaner : step 1 (fit on train only)
    Pipeline --> SimpleImputer : step 2
    Pipeline --> StandardScaler : step 3
    Pipeline --> Sampler : optional step (imbalance strategy)
    Pipeline --> Estimator : final step
    Sampler <|.. _SafeRandomUnderSampler
    Sampler <|.. _CappedSMOTE
    Estimator <|.. RandomForestClassifier
    Estimator <|.. LogisticRegression
    Estimator <|.. XGBClassifier
```

## 5. API (`app/api`)

### 5.1 Class view

```mermaid
classDiagram
    class ModelService {
        +config
        +bundle
        +is_loaded: bool
        +load_model()
        +model_info() dict
        +latest_replacement_list_path(date) Path
        +read_replacement_list(date, top_k) DataFrame
        +read_drive_history(serial, days) DataFrame
        +read_performance() dict
        +read_drift_status() dict
    }
    class FastAPIApp {
        startup: load service
        request logging
        exception handler -> ErrorResponse
    }
    FastAPIApp --> ModelService
    ModelService --> "src.score" : uses
```

### 5.2 Endpoints

| Method | Path | Params | Response | Errors |
| --- | --- | --- | --- | --- |
| GET | `/` | – | message, docs, version | – |
| GET | `/health` | – | `HealthResponse{status, model_loaded}` | – |
| GET | `/model-info` | – | `ModelInfoResponse{model_name, active_drive_model, train/validation/test periods, threshold?, horizon_days}` | – |
| GET | `/replacement-list` | `date?`, `top_k=50` (≥1) | `{date, top_k, rows[serial, model, date, risk, flagged, vault?, pod?, slot?, contributors[]]}` | 404 no list |
| GET | `/drives/{serial_number}/history` | `days=30` (≥1) | `{serial, days, points[date, smart_5/187/197/198/194 raw?]}` | 404 unknown drive |
| GET | `/performance` | – | validation metrics, test metrics?, validation scores?, costs, alert budget | – |
| GET | `/drift-status` | – | `{status, reason, psi[]}` | 404 no monitoring report |
| POST | `/score` | body `ScoreRequest` | `ScoreResponse{serial, date, risk, flagged, threshold, contributors}` | 422 invalid/other model; 503 model not loaded |

`ScoreRequest`: `serial`, `model`, `snapshots[]` (each requires `date`, allows extra SMART fields). Validators: ≥ 15 snapshots, unique dates, sorted oldest first. All errors are normalized to `{error, detail}`.

### 5.3 Scoring path (`POST /score`)
snapshots → DataFrame → `build_feature_table` → select `feature_cols` → `score_snapshots` on newest row → `top_contributors`. Same code path as batch (`tests/test_api.py` asserts API score equals batch score).

```mermaid
sequenceDiagram
    actor C as Client
    participant API as FastAPI /score
    participant SVC as ModelService
    participant FEAT as src.features
    participant SCORE as src.score
    C->>API: POST /score {serial, model, snapshots[]}
    API->>API: validate ScoreRequest (>=15 snapshots, unique/sorted dates)
    API->>SVC: is_loaded?
    SVC-->>API: bundle (pipeline, feature_cols, threshold)
    API->>FEAT: build_feature_table(snapshots)
    FEAT-->>API: feature_df
    API->>SCORE: score_snapshots(feature_df, bundle)
    SCORE-->>API: risk, flagged
    API->>SCORE: top_contributors(pipeline, row)
    SCORE-->>API: contributors[]
    API-->>C: ScoreResponse{risk, flagged, threshold, contributors}
```

### 5.4 `ModelService` data sources
- `read_replacement_list`: requested date or lexicographically latest `daily_replacement_list_*.csv`.
- `read_drive_history`: tail rows from `data/processed/features.parquet`.
- `read_performance`: `threshold.json`, `test_results.json`, optional `validation_scores.parquet`, plus configured costs.
- `read_drift_status`: `monitoring_report.csv` joined with `drift_status.json` (default `stable` if JSON missing).

## 6. Dashboard (`app/ui`)

| File | API calls | Behaviour |
| --- | --- | --- |
| `api_client.py` | – | `get(path, params)` cached 60 s; `post(path, body)`; returns JSON or `ApiError` (never raises on network/HTTP errors). |
| `streamlit_app.py` | `/health`, `/model-info`, `/replacement-list?top_k=1000` | Home KPIs; message with retry button if API down. |
| `pages/1_Replacement_List.py` | `/replacement-list`, `/model-info` | Date + top-K controls, risk-highlighted table, CSV download. |
| `pages/2_Drive_Detail.py` | `/replacement-list?top_k=1000`, `/drives/{serial}/history?days=30` | Drive picker, SMART history charts, risk and contributors. |
| `pages/3_Model_Performance.py` | `/performance` | Validation/test metrics; threshold what-if slider using `compute_metrics`/`confusion_values`; confusion matrix. |
| `pages/4_Drift_Monitor.py` | `/drift-status` | Status, reason, PSI bar chart with 0.2 line (hard-coded). |

```mermaid
sequenceDiagram
    actor E as Engineer
    participant PAGE as Streamlit page
    participant AC as app/ui/api_client.py
    participant API as FastAPI
    E->>PAGE: opens page
    PAGE->>AC: get(path, params)
    AC->>API: HTTP GET (cached 60s)
    alt API reachable
        API-->>AC: 200 JSON
        AC-->>PAGE: dict/list
    else network/HTTP error
        API--xAC: error
        AC-->>PAGE: ApiError(message)
    end
    PAGE-->>E: table/chart, or a friendly error with retry
```

## 7. Chatbot (`chatbot/`)

### 7.1 Components

```mermaid
flowchart LR
    U[User text] --> C[nlu.predict_intent<br/>simple | lstm]
    U --> E[entities.extract_entities]
    C -->|intent, confidence| G{confidence >= threshold 0.6?}
    G -- no --> FB[fallback response]
    G -- yes --> DM[dialogue_manager.handle]
    E --> DM
    DM -->|GET| API[(FastAPI)]
    DM --> R[responses.render]
    R --> OUT[Reply]
```

```mermaid
sequenceDiagram
    actor U as User
    participant UI as chatbot/streamlit_app.py
    participant NLU as nlu.predict_intent
    participant ENT as entities.extract_entities
    participant DM as dialogue_manager.handle
    participant API as FastAPI
    participant R as responses.render
    U->>UI: types a message
    UI->>NLU: predict_intent(text, variant)
    NLU-->>UI: (intent, confidence)
    UI->>ENT: extract_entities(text)
    ENT-->>UI: entities
    alt confidence < 0.6
        UI->>R: render("fallback", {})
    else confidence >= 0.6
        UI->>DM: handle(intent, entities, base_url)
        DM->>API: GET endpoint(s)
        API-->>DM: JSON or error
        DM-->>UI: context dict
        UI->>R: render(intent, context)
    end
    R-->>UI: reply text
    UI-->>U: shows reply
```

### 7.2 Settings (`settings.py`)
API URL `http://localhost:8000`, default top-K 10, confidence threshold 0.6, history 30 days, max vocab 1000, max sequence length 20.

### 7.3 NLU
- Data: `data/intents.json` (`intents[].tag/patterns/responses`).
- Tags — small talk: `greeting`, `goodbye`, `thanks`, `help`, `fallback`. Domain: `count_failures`, `list_top_risk_drives`, `drive_lookup`, `model_info`, `feature_importance`, `location_risk`, `drift_check`, `model_performance`.
- Preprocessing (`nlu_preprocessing.py`): `tokenize` (lowercase, strip punctuation, lemmatize, fallback split), `build_vocab`, `bow_vector`, `vectorize_corpus_bow`, `build_keras_tokenizer`, `texts_to_padded_sequences`.
- Models (`train.py`, Adam, sparse categorical cross-entropy, 200 epochs, batch 8, seed 42, stratified 80/20):
  - **simple:** BoW → Dense128 ReLU → Dropout0.5 → Dense64 ReLU → Dropout0.5 → Softmax.
  - **lstm:** Embedding(16) → LSTM(32) → Softmax.
- Artifacts: `models/*.keras`, `tokenizer.json`, `vectorizer_vocab.json`, `label_classes.json`, `reports/training_report.json`.
- `nlu.predict_intent(text, variant) -> (intent, confidence)`; cached loading; `ValueError` on unknown variant.

### 7.4 Entities (`entities.py`)
Regex extractors: `extract_serial_number` (mixed alphanumeric, 6–20 chars), `extract_top_k`, `extract_date` (ISO or `latest`), `extract_vault_id`, `extract_pod_id`, `mentions_ssd`, `mentions_hdd`; `extract_entities(text) -> dict`.

### 7.5 Dialogue manager

| Intent | API usage |
| --- | --- |
| `list_top_risk_drives` | `GET /replacement-list` |
| `drive_lookup` | `GET /drives/{serial}/history` (+ replacement list) |
| `model_info` | `GET /model-info` |
| `model_performance` | `GET /performance` |
| `drift_check` | `GET /drift-status` |
| `count_failures` | counts rows of `/replacement-list` (top 1000 sample) |
| `feature_importance` | counts contributor frequency across list rows |
| `location_risk` | counts vaults/pods of flagged rows |
| small talk | no API call |

API errors are converted to friendly messages via `api_client.ApiError`. `responses.render(intent, context)` uses JSON templates; no free-form generation.

### 7.6 UI
`chatbot/streamlit_app.py` (port 8502): API URL, classifier selector, confidence slider, reset button, debug view.

## 7a. Gen AI Chatbot (`genai_chatbot/`)

A separate, standalone Gemini-powered assistant alongside `chatbot/` — not a replacement.
Own isolated venv (`genai_chatbot/.venv`): same TensorFlow/Streamlit/protobuf pins as
`chatbot/requirements.txt` (needed for the fallback path) plus `google-genai`,
`python-dotenv`, `fastapi`, `uvicorn`. Verified with `pip check` that `google-genai` (no
protobuf/numpy dependency of its own) coexists with `tensorflow-cpu==2.17.0` in one venv.

### 7a.1 Components

```mermaid
flowchart LR
    U[User text] --> GC[gemini_client.run_chat_turn]
    GC -->|tool call| T[tools.py<br/>5 validated wrappers]
    T -->|GET| API[(FastAPI)]
    GC -->|Gemini error/timeout/quota| FB[fallback.py<br/>reuses chatbot/nlu+entities+dialogue_manager+responses]
    GC --> OUT[Reply + citations]
    FB --> OUT
```

**Class diagram — module structure:**

```mermaid
classDiagram
    class settings {
        +GEMINI_API_KEY: str
        +GEMINI_MODEL: str
        +DEFAULT_MAIN_API_URL: str
        +MAX_TOOL_ROUNDS: int
    }
    class tools {
        +get_replacement_list(top_k, date) dict
        +get_model_info() dict
        +get_drive_history(serial_number, days) dict
        +get_drift_status() dict
        +get_model_performance() dict
        +ALL_TOOLS: list
        +BY_NAME: dict
    }
    class gemini_client {
        +GeminiUnavailableError
        +get_client() Client
        +run_chat_turn(history, message) tuple
        +turns_to_contents(turns) list
        +contents_to_turns(contents) list
    }
    class fallback {
        +answer(user_message, variant) dict
    }
    class narrate {
        +narrate(kind, data) tuple
    }
    class api {
        +POST /chat
        +POST /narrate/feature-importance
        +POST /narrate/drift
        +POST /narrate/performance
    }
    api --> gemini_client : uses
    api --> fallback : on GeminiUnavailableError
    api --> narrate : uses
    gemini_client --> tools : tools.ALL_TOOLS
    gemini_client --> settings
    tools --> settings
    fallback --> settings
    fallback ..> chatbot_nlu : reuses
    fallback ..> chatbot_dialogue_manager : reuses
    class chatbot_nlu {
        <<external, chatbot/nlu.py>>
    }
    class chatbot_dialogue_manager {
        <<external, chatbot/dialogue_manager.py>>
    }
```

### 7a.2 Settings (`settings.py`)
Loads `genai_chatbot/.env` via `python-dotenv` (soft-fails if not installed). `GEMINI_API_KEY`,
`GEMINI_MODEL` (default `gemini-flash-latest` — a `-latest` alias avoids breakage when a
pinned model version is deprecated for new API keys), main API URL, own API URL,
`MAX_TOOL_ROUNDS`.

### 7a.3 Tools (`tools.py`)
Five functions wrap the same 5 read-only main-API endpoints the classic chatbot uses
(`get_replacement_list`, `get_model_info`, `get_drive_history`, `get_drift_status`,
`get_model_performance`), reusing `chatbot/api_client.py`. Each validates/clamps Gemini's
function-call arguments before calling the API (top_k bounds, serial-number regex, date
format) — model-supplied arguments are treated as untrusted input.

### 7a.4 Gemini chat engine (`gemini_client.py`)
Manual (not automatic) function-calling via `google.genai.Client.models.generate_content`
with `tools=tools.ALL_TOOLS` and `automatic_function_calling.disable=True`. Loops while
`response.function_calls` is non-empty (capped at `MAX_TOOL_ROUNDS`): executes each tool,
appends a `types.Content(role="user", parts=[Part.from_function_response(...)])` turn (the
Gemini API has no "tool" role, unlike OpenAI — function responses go back as `role="user"`),
and re-calls the model. Citations are built deterministically from the tool name + args
actually invoked, not left to the model to self-report. `turns_to_contents`/
`contents_to_turns` convert between plain `{role, text}` turns (for the stateless FastAPI
request/response) and SDK `Content` objects.

### 7a.5 Fallback (`fallback.py`)
On any Gemini failure (`GeminiUnavailableError` — auth, network, quota/429, or a model/role
error), the TRUE legacy pipeline runs: `chatbot.nlu.predict_intent` →
`chatbot.entities.extract_entities` → `chatbot.dialogue_manager.handle` →
`chatbot.responses.render`, unmodified. The response always carries a visible citation stating
Gemini was unavailable and that the TensorFlow classifier answered instead.

### 7a.6 Dashboard narration (`narrate.py`)
Single-turn (no tool-calling) prompts for the main dashboard's "Explain/Summarize with AI"
buttons: feature-importance (SHAP contributor names + risk score — no magnitude/direction is
available, so none is invented), drift (status/reason/PSI table), and performance (validation/
test metrics). Falls back to a plain templated string (not the TensorFlow model — narration
isn't an intent-classification problem) if Gemini fails.

### 7a.7 API (`api.py`, port 8600) and UI (`streamlit_app.py`, port 8503)
`POST /chat` (message + history → answer + citations + source + updated history),
`POST /narrate/{feature-importance,drift,performance}` (already-fetched dashboard JSON →
narrative text). The Streamlit chat UI keeps multi-turn history in `st.session_state` and
replays it to the stateless API each turn; it visually flags fallback answers.

### 7a.8 Dashboard integration
`config.yaml` has `genai_api_url`; `app/ui/api_client.py` has `get_narrative(kind, data)`;
pages 2/3/4 each have a button-gated "Explain/Summarize with AI" expander (not called
automatically on page load, to control Gemini API cost).

### 7a.9 Sequence diagram — chat turn, with fallback

```mermaid
sequenceDiagram
    actor U as User
    participant UI as genai_chatbot/streamlit_app.py
    participant GAPI as genai_chatbot/api.py
    participant GC as gemini_client
    participant GEM as Gemini API
    participant T as tools.py
    participant API as Main FastAPI
    participant FB as fallback.py
    U->>UI: types a message
    UI->>GAPI: POST /chat {message, history}
    GAPI->>GC: run_chat_turn(history, message)
    GC->>GEM: generate_content(tools=ALL_TOOLS)
    alt Gemini call fails (auth/network/quota/role error)
        GEM-->>GC: error
        GC-->>GAPI: raise GeminiUnavailableError
        GAPI->>FB: answer(message)
        FB->>FB: chatbot.nlu + entities + dialogue_manager + responses
        FB-->>GAPI: {answer, citations, source: fallback}
    else Gemini responds with function_calls
        GEM-->>GC: function_call(s)
        loop up to MAX_TOOL_ROUNDS
            GC->>T: execute tool(args)
            T->>API: GET endpoint
            API-->>T: JSON
            T-->>GC: result dict
            GC->>GEM: function_response
            GEM-->>GC: next response
        end
        GEM-->>GC: final text
        GC-->>GAPI: {answer, citations, source: gemini}
    end
    GAPI-->>UI: ChatResponse
    UI-->>U: shows reply + citations (+ fallback warning if applicable)
```

## 8. Tests

| File | Covers |
| --- | --- |
| `test_labels.py` | 30-day boundaries, failure-day removal, unknown trailing negatives |
| `test_features.py` | No-future leakage, train-only cleaner/imputer, column exclusions |
| `test_split.py` | Ordering, purge, expanding-window CV |
| `test_monitor.py` | PSI behaviour, status rules incl. recall drop |
| `test_score.py` | Daily list ordering/fields with mocked scoring |
| `test_api.py` | `/health`, `/score` validation (422), 404 unknown drive, API/batch score parity |
| `test_ui_helpers.py` | API client error handling, threshold math parity |
| `test_chatbot_entities.py` | Entity extraction |
| `test_chatbot_dialogue.py` | Intent dispatch, error handling, aggregations, small talk |
| `test_chatbot_nlu.py` | Tokenization and both classifiers (skipped without TF/NLTK/artifacts) |
| `test_genai_tools.py` | Tool arg validation/clamping, correct endpoint mapping (no heavy deps required) |
| `test_genai_fallback.py` | True fallback path + visible citation (skips without TF/NLTK/trained artifacts) |
| `test_genai_narrate.py` | Narration prompt construction + template fallback (skips without `google-genai`) |

Run: `.\.venv\Scripts\python.exe -m pytest tests/ -q`.

## 9. Execution order

```
profile -> ingest -> labels -> eda -> features -> split -> evaluate -> train -> tune
 -> threshold --step freeze -> threshold --step test -> ablation -> monitor -> score
```

Serving: `uvicorn app.api.main:app` (port 8000), `streamlit run app/ui/streamlit_app.py`; chatbot in its own venv (`streamlit run chatbot/streamlit_app.py --server.port 8502`). Gen AI chatbot in its own venv: `uvicorn genai_chatbot.api:app --port 8600 --reload` and `streamlit run genai_chatbot/streamlit_app.py --server.port 8503` (requires `genai_chatbot/.env` with `GEMINI_API_KEY`). After source changes without `--reload`, processes must be fully restarted.

## 10. Error handling and edge cases

| Case | Handling |
| --- | --- |
| Bundle has no frozen threshold | `load_bundle` raises; API stays unloaded → 503 on `/score` |
| Drive with < 15 days of history | Skipped in batch list; 422 in `/score` |
| Resampler target ratio already met | `_SafeRandomUnderSampler` no-op |
| CV fold empty after purge | Fold skipped |
| Test set re-evaluation | Blocked unless `--force` |
| Missing drift report | `/drift-status` 404 |
| API unreachable | UI/chatbot show friendly message (`ApiError`) |
| Low NLU confidence | Fallback response |
| Gemini unavailable (auth/network/quota/role error) | `GeminiUnavailableError` caught → true fallback to the legacy TF classifier, answer tagged with a visible citation |
| Gemini-proposed tool arguments invalid | Validated/clamped in `genai_chatbot/tools.py`; e.g. invalid serial numbers rejected without calling the API |
