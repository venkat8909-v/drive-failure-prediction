# High-Level Design (HLD) — Hard-Drive Failure Early-Warning System

## 1. Purpose and scope

The system predicts, for each hard drive on each day, whether it will fail within the next **30 days** (`horizon_days` in `config.yaml`). It produces a short, ranked **daily replacement list** so that engineers can replace drives proactively.

Source data: Backblaze Drive Stats (daily SMART snapshots per drive, one CSV per day, grouped by quarter).

In scope:
- Offline ML pipeline (profile → ingest → label → EDA → features → train → tune → threshold → ablation → monitor).
- Batch scoring (nightly) and an online scoring API.
- Local demo UIs: Streamlit dashboard, a rule-based intent chatbot, and an optional Gemini-based Gen AI chatbot with dashboard narration.

Out of scope (see PRD): production deployment, authentication, databases, cloud hosting, deep-learning failure prediction.

## 2. Key design decisions

| Decision | Rationale |
| --- | --- |
| Single configuration file (`config.yaml`), loaded by `src/config.py` | No hard-coded paths/thresholds; one place to change quarters, costs, budget. |
| One active drive model (`TOSHIBA MG08ACA16TEY`), chosen by profiling | Failure patterns are model-specific; this model has the most failures in train+validation. |
| Strict chronological split with a purge gap ≥ horizon | Prevents label/feature leakage across time. |
| Test set evaluated once with a frozen threshold | Avoids tuning on test data. |
| Cost-based threshold under a daily alert budget | Missed failures (50,000) cost far more than false alarms (2,000); accuracy is misleading on ~1–9% positives. |
| All preprocessing fitted on train only (`TrainOnlyCleaner`, imputer) inside one sklearn/imblearn pipeline | No train/test contamination; identical transformations in training, batch scoring and API. |
| Single serialized artifact `models/model_bundle.joblib` | One source of truth consumed by batch scoring, API, and monitoring. |
| UI and chatbot talk to the system **only through the API** | Loose coupling; UI can be replaced without touching ML code. |
| Chatbot in its own virtual environment | TensorFlow 2.17 pins conflict with the main env's numpy/protobuf/streamlit versions. |
| Gen AI chatbot (`genai_chatbot/`) is a separate standalone app, not a replacement for the rule-based chatbot | Keeps the fully-explainable classical-NLP teaching example intact while adding an LLM option; reuses the rule-based chatbot as an automatic fallback. |
| Manual (not automatic) Gemini function-calling, with deterministic app-built citations | Traces every answer to the exact tool call (or fallback) that produced it, instead of trusting the model to self-report sources. |

## 3. Data split (time-based)

| Quarter | Role |
| --- | --- |
| 2025 Q3 | Train |
| 2025 Q4 | Validation |
| 2026 Q1 | Test |
| 2026 Q2 | Drift demo |

## 4. System context

```mermaid
flowchart LR
    BB[(Backblaze Drive Stats CSVs)] --> PIPE[Offline ML Pipeline<br/>src/*]
    PIPE --> ART[(Artifacts<br/>models/ reports/ data/processed/ mlruns/)]
    ART --> BATCH[Batch Scoring<br/>src/score.py]
    ART --> API[FastAPI Service<br/>app/api]
    BATCH --> ART
    API --> UI[Streamlit Dashboard<br/>app/ui]
    API --> BOT[Chatbot<br/>chatbot/]
    API --> GAPI[Gen AI Service<br/>genai_chatbot/api.py]
    GEMINI[[Gemini API<br/>external]] --> GAPI
    GAPI -. fallback .-> BOT
    GAPI --> GCHAT[Gen AI Chat UI<br/>genai_chatbot/streamlit_app.py]
    UI -. narration .-> GAPI
    ENG([Reliability engineer]) --> UI
    ENG --> BOT
    ENG --> GCHAT
    OPS([Ops scheduler / nightly job]) --> BATCH
```

## 5. Logical architecture

```mermaid
flowchart TB
    subgraph Data layer
        RAW[data/raw/data_Q*]
        PROC[data/processed/*.parquet]
        REP[reports/*]
        MODEL[models/model_bundle.joblib]
        MLR[mlruns/ MLflow]
    end

    subgraph ML pipeline - src/
        PROFILE[profile] --> INGEST[ingest] --> LABELS[labels] --> EDA[eda]
        LABELS --> FEAT[features] --> SPLIT[split]
        SPLIT --> EVAL[evaluate / baselines]
        SPLIT --> TRAIN[train] --> TUNE[tune] --> THR[threshold]
        THR --> ABL[ablation]
        THR --> MON[monitor]
        THR --> SCORE[score]
    end

    subgraph Serving - app/
        SVC[ModelService] --> FAPI[FastAPI endpoints]
        FAPI --> DASH[Streamlit pages x4]
    end

    subgraph Conversational - chatbot/
        NLU[NLU: Keras BoW / LSTM] --> DM[Dialogue manager] --> RESP[Template responses]
    end

    subgraph Gen AI - genai_chatbot/
        TOOLS[tools.py: 5 validated endpoint wrappers] --> GCLIENT[gemini_client.py: manual function-calling]
        GCLIENT --> GFAPI[api.py: /chat, /narrate/*]
        GCLIENT -. Gemini unavailable .-> FALLBACK[fallback.py: reuses chatbot/'s NLU+dialogue+responses]
        GFAPI --> GUI[streamlit_app.py]
    end

    RAW --> PROFILE
    INGEST --> PROC
    TUNE --> MODEL
    THR --> MODEL
    SCORE --> REP
    MON --> REP
    MODEL --> SVC
    REP --> SVC
    PROC --> SVC
    FAPI --> DM
    FAPI --> TOOLS
    DASH -. narration .-> GFAPI
    TRAIN --> MLR
    TUNE --> MLR
```

## 6. Major components

| Component | Location | Responsibility |
| --- | --- | --- |
| Configuration | `config.yaml`, `src/config.py` | Quarter roles, horizon, seed, costs, alert budget, PSI threshold, cleaning params. |
| Profiling & ingestion | `src/profile.py`, `src/ingest.py` | DuckDB profiling of raw CSVs, model selection, drive sampling (all failed + 10% healthy), SMART column selection, Parquet output. |
| Labelling | `src/labels.py` | 30-day failure label; removes failure-day rows and unlabellable trailing rows. |
| EDA | `src/eda.py` | Train-only analysis, leakage scan, missingness, group analysis. |
| Feature engineering | `src/features.py` | History deltas, context deviations, `TrainOnlyCleaner`, preprocessing pipeline. |
| Splitting | `src/split.py` | Chronological splits, purge, expanding-window CV, unseen-drive subset, deliberately wrong random split. |
| Evaluation | `src/evaluate.py` | Metrics, plots, top-K recall, trivial/rule baselines. |
| Training | `src/train.py`, `src/tune.py` | Model × imbalance-strategy comparison, regularisation study, random-search tuning, MLflow tracking. |
| Threshold & test | `src/threshold.py` | Cost-based threshold on validation; single final test evaluation. |
| Ablation | `src/ablation.py` | Impact of location/legacy features; permutation importance. |
| Monitoring | `src/monitor.py` | PSI feature drift, weekly summary, stable/warning/retrain status, rollout plan. |
| Scoring | `src/score.py` | Shared batch/API scoring, SHAP/coefficient top contributors, daily list. |
| API | `app/api` | Read-only access to reports plus `POST /score` for ad-hoc scoring. |
| Dashboard | `app/ui` | Four pages: replacement list, drive detail, model performance, drift monitor. |
| Chatbot | `chatbot/` | Intent classification (BoW dense net or LSTM), regex entity extraction, API-backed answers via templates. |
| Gen AI chatbot | `genai_chatbot/` | Gemini (`google-genai`) function-calling agent over the same 5 read-only endpoints; dashboard narration endpoints (`/narrate/*`); automatic fallback to the rule-based chatbot (with a visible citation) if Gemini is unavailable. |

## 7. Main data flows

### 7.1 Training flow

```mermaid
sequenceDiagram
    participant R as Raw CSVs
    participant P as Pipeline
    participant M as MLflow
    participant B as model_bundle.joblib
    R->>P: profile, ingest (selected model, sampled drives)
    P->>P: label (30-day), engineer features
    P->>P: split by quarter + purge
    P->>M: compare models x imbalance strategies
    P->>M: tune best (purged expanding CV, random search)
    P->>B: save pipeline (threshold unfrozen)
    P->>P: freeze threshold on validation (cost + alert budget)
    P->>B: persist frozen threshold
    P->>P: evaluate test once
```

### 7.2 Batch scoring flow

Snapshots → `build_daily_list` (≥15 days history per drive, feature table, score latest row) → top-K by risk (K = `alert_budget_k`) → add location and top contributors → `reports/daily_replacement_list_{date}.csv`.

### 7.3 Serving flow

```mermaid
sequenceDiagram
    participant U as User
    participant S as Streamlit / Chatbot
    participant A as FastAPI
    participant F as Files (reports, processed, bundle)
    U->>S: open page / ask question
    S->>A: HTTP GET/POST
    A->>F: read CSV/JSON/Parquet or score with bundle
    F-->>A: data
    A-->>S: JSON
    S-->>U: table, chart, or text reply
```

## 8. Interfaces

| Interface | Type | Consumers |
| --- | --- | --- |
| `GET /health`, `/model-info`, `/replacement-list`, `/drives/{serial}/history`, `/performance`, `/drift-status` | REST/JSON | Dashboard, chatbot, Gen AI chatbot tools |
| `POST /score` | REST/JSON | Ad-hoc clients (not used by either chatbot) |
| `POST /chat`, `POST /narrate/{feature-importance,drift,performance}` (`genai_chatbot/api.py`, port 8600) | REST/JSON | Gen AI chat UI, dashboard "Explain with AI" buttons |
| `model_bundle.joblib` | File | score, API, threshold, ablation, monitor |
| `reports/*` | CSV/JSON/MD/PNG | API, humans |
| MLflow `mlruns/` | Local file store | Developers |

## 9. Non-functional considerations

- **Correctness / leakage:** time-ordered splits, purge ≥ horizon, train-only preprocessing, tests for no-future-leakage and label boundaries.
- **Reproducibility:** seed 42, deterministic MD5-based healthy-drive sampling, config-driven paths, MLflow runs.
- **Performance:** DuckDB for raw CSV scans (one grouped query per quarter); SMOTE input capped at 500k rows; typical full training takes ~10–15 minutes.
- **Observability:** request logging in API, PSI drift monitoring, rollout plan with retrain triggers.
- **Security:** local demo only; no auth, no DB, no cloud. Do not expose the API publicly as is. Gemini's function-call arguments are treated as untrusted input and validated/clamped before use (`genai_chatbot/tools.py`); the Gemini API key is only ever read server-side from a gitignored `.env` file, never exposed to a browser.
- **Portability:** Windows/PowerShell development; Python venv `.venv`; separate venv for the chatbot; `genai_chatbot/` also uses its own isolated venv (same TensorFlow pin as `chatbot/`, plus `google-genai`) — verified compatible with `pip check`.
- **Testability:** pytest suite, one file per module group (API, features, labels, split, monitor, score, UI helpers, chatbot).

## 10. Known limitations

- Train positive rate (~9%) is much higher than validation/test (~1.5–1.8%) because failures concentrate in Q3 2025; this is a data property.
- The same drive sample appears in every quarter, so "unseen drive/vault" ablations are empty.
- SMART 187/188/197 are 100% null for the active model and are dropped.
- Chatbot failure counts are derived from the top-1000 replacement list rows, not an all-drive count.
- Drift quarter (Q2 2026) triggers `retrain` status (PSI > 0.2 on many features) — expected, demonstrates the monitor.
- Gemini model names/availability change frequently (a pinned model such as `gemini-2.5-flash` can 404 for new API keys); `genai_chatbot/settings.py` defaults to a `-latest` alias to reduce breakage.
- Gen AI chatbot answers are not guaranteed free of hallucination; every answer is grounded in cited tool-call results, but the surrounding natural-language phrasing is still model-generated.

## 11. Technology stack

| Area | Technology |
| --- | --- |
| Data | DuckDB, pandas, pyarrow (Parquet) |
| ML | scikit-learn, imbalanced-learn, XGBoost, SHAP, MLflow |
| API | FastAPI, Pydantic, Uvicorn |
| UI | Streamlit, Plotly/Altair, requests/httpx |
| Chatbot | TensorFlow-CPU/Keras, NLTK, Streamlit (isolated env) |
| Gen AI chatbot | `google-genai` (Gemini), FastAPI, Streamlit (isolated env, same TensorFlow pin as chatbot for its fallback) |
| Test | pytest |
