# PRD — Conversational Assistant for the Drive Failure Early-Warning System

**Project:** NLU-based chatbot for the Hard-Drive Failure Early-Warning System **Version:** 0.1 (draft for review) **Status:** Not part of the original PRD; this document covers the `chatbot/` extension only.

---

## 1. Purpose

Give reliability engineers a conversational, natural-language way to ask the questions they already ask of the dashboard — "what's the top risk drive right now?", "show me drive X's history", "is the model drifting?" — without navigating pages. The chatbot is a thin, read-mostly client of the existing FastAPI service; it does not add any new ML prediction logic of its own.

## 2. Relationship to the main project

This PRD is an **addendum**, not a replacement, for [`PRD — Hard-Drive Failure Early-Warning System.md`](PRD%20—%20Hard-Drive%20Failure%20Early-Warning%20System.md). That document governs the failure-prediction model, the batch/API serving paths, and the Streamlit dashboard. The chatbot:

- Is **out of scope** of the original PRD (confirmed: no mention of chat, NLU, dialogue or bots there).
- Consumes the same FastAPI endpoints as the dashboard (`/replacement-list`, `/model-info`, `/drives/{serial}/history`, `/performance`, `/drift-status`); it does not call `/score` and does not read files directly.
- Runs in its **own Python virtual environment** because `tensorflow-cpu==2.17.0` pins `numpy<2.0` and `protobuf<5.0`, which conflict with the main project's numpy 2.x and Streamlit's protobuf>=5.26 requirement.

## 3. Problem Statement

The dashboard requires engineers to know which page answers which question. A chat interface lets them ask in plain English and get the same underlying data, which is faster for quick checks (a single drive, a quick drift sanity check) during on-call or standup.

## 4. Goals and Non-Goals

**Goals**

1. Classify a user utterance into one of a fixed set of intents using a trained text classifier (no LLM, no external API call for NLU).
2. Extract structured entities (serial number, top-K, date, vault/pod id, drive type) from the utterance with regex.
3. Answer each supported intent by calling the existing FastAPI service and rendering a templated response — never free-form generation.
4. Support two interchangeable classifier backends (bag-of-words dense network, and an LSTM over a padded token sequence) so students can compare simple vs. sequence models on the same intent data.
5. Gracefully handle low-confidence predictions (fallback response) and API failures (friendly error, no stack traces).
6. Run as a second local Streamlit app, independent of the main dashboard process.

**Non-goals**

- No generative/LLM-based answers; all responses come from a fixed template set keyed by intent.
- No new predictive modelling — the chatbot never scores a drive itself (it does not call `POST /score`).
- No multi-turn slot-filling or memory beyond the current turn (no conversation state machine).
- No authentication, multi-user session management, or deployment beyond local demo.
- No support for languages other than English.

## 5. Users and Stakeholders

| Persona | Need |
| --- | --- |
| Data-centre reliability engineer | Quick natural-language answers without opening dashboard pages |
| ML/NLP student (secondary) | A small, realistic intent-classification + dialogue-management exercise built on real backend data |
| Mentor | A teaching example of classical NLU (BoW vs. LSTM) contrasted with the main project's tabular ML |

## 6. Data

**Training data:** [`chatbot/data/intents.json`](../chatbot/data/intents.json) — a hand-authored set of intents, each with a `tag`, a list of example `patterns` (training utterances), and a list of templated `responses`.

**Supported intents:**

| Category | Tags |
| --- | --- |
| Small talk | `greeting`, `goodbye`, `thanks`, `help`, `fallback` |
| Domain queries | `count_failures`, `list_top_risk_drives`, `drive_lookup`, `model_info`, `feature_importance`, `location_risk`, `drift_check`, `model_performance` |

**Entities extracted from raw text (regex, no ML):** drive serial number, requested top-K count, date (ISO or relative terms like "latest"), vault id, pod id, and whether the user mentioned SSD/HDD.

**No PII or sensitive data** — intents and patterns are synthetic operational phrasing; entities extracted at runtime are drive serial numbers and operational IDs already present in the Backblaze dataset.

## 7. Functional Requirements

| ID | Requirement |
| --- | --- |
| FR-1 | **Intent data:** maintain a versioned `intents.json` with tag/patterns/responses that can be extended without code changes. |
| FR-2 | **Preprocessing:** a shared tokenizer (lowercase, punctuation stripped, lemmatized, with a safe split fallback if NLTK data is unavailable) used identically for training and inference. |
| FR-3 | **Classifier — simple:** binary bag-of-words input → Dense(128, ReLU) → Dropout(0.5) → Dense(64, ReLU) → Dropout(0.5) → Softmax over intents. |
| FR-4 | **Classifier — LSTM:** Keras tokenizer with a capped vocabulary → padded integer sequences → Embedding(16) → LSTM(32) → Softmax over intents. |
| FR-5 | **Training:** both classifiers trained with Adam, sparse categorical cross-entropy, a stratified 80/20 split, fixed seed, and a fixed epoch/batch budget; training curves and a JSON report are saved as artifacts. |
| FR-6 | **Inference:** a single `predict_intent(text, variant)` entry point returns `(intent, confidence)` for either trained variant, loading cached artifacts. |
| FR-7 | **Entity extraction:** regex-based extraction for serial number, top-K, date, vault id, pod id, and SSD/HDD mention, independent of the intent classifier. |
| FR-8 | **Confidence gating:** utterances below a configurable confidence threshold (default 0.6) always receive the fallback response instead of a (possibly wrong) domain answer. |
| FR-9 | **Dialogue management:** one handler per domain intent that calls the matching FastAPI GET endpoint and shapes the result into a response context (e.g., counting flagged rows by vault/pod for `location_risk`, counting contributor frequency for `feature_importance`). |
| FR-10 | **Response rendering:** render the handler's context into one of the intent's templated responses; never construct free text outside the template set. |
| FR-11 | **Error handling:** API/network failures surface as a short, user-readable message (no raw exceptions, no stack traces) and do not crash the session. |
| FR-12 | **UI:** a Streamlit chat app with: API base URL field, classifier variant selector (simple/LSTM), confidence-threshold slider, conversation reset, and an optional debug panel showing intent/confidence/entities for the last turn. |
| FR-13 | **Isolation:** the chatbot ships its own `requirements.txt` and is documented to run in its own virtual environment, separate from the main project's `.venv`. |

## 8. NLU / ML Requirements

### 8.1 Problem framing

This is a **closed-set, single-turn intent classification** problem (not open-domain NLG), paired with **rule-based entity extraction**. The two trained models exist to compare a simple bag-of-words classifier against a sequence model (LSTM) on the same small intent corpus — a teaching contrast, not a production accuracy target.

### 8.2 Evaluation

- Stratified train/validation split (80/20) over the patterns in `intents.json`, fixed seed for reproducibility.
- Track training/validation accuracy curves per epoch for both variants (`reports/figures` training curves) and summarize in `reports/training_report.json`.
- Manually spot-check confusion between semantically close intents (e.g., `model_performance` vs. `model_info`, `drift_check` vs. `location_risk`).

### 8.3 Confidence and fallback

- A single global confidence threshold (default 0.6, user-adjustable in the UI) gates every domain intent.
- Below threshold → `fallback` response, regardless of the top predicted label.

### 8.4 Entities vs. intents

Entities are extracted independently of the intent classifier (plain regex), so a misclassified intent does not corrupt entity extraction and vice versa. This keeps the two concerns testable in isolation (see `tests/test_chatbot_entities.py` and `tests/test_chatbot_nlu.py`).

### 8.5 Known accuracy limitation

`count_failures` is answered from the sample returned by `/replacement-list` (top 1,000 rows), not an independent full-population count — acceptable for a demo, called out explicitly so it is not mistaken for an exact count.

## 9. System Requirements

### 9.1 Software

| Category | Requirement |
| --- | --- |
| Language | Python 3.10+ (separate venv from the main project) |
| NLU/ML | `tensorflow-cpu==2.17.0` (Keras), `nltk==3.9.1` |
| Serving/UI | `streamlit==1.35.0` (pinned below the main project's Streamlit due to the protobuf conflict), `httpx==0.28.1` |
| Shared | `scikit-learn`, `matplotlib` (unpinned, for reports/plots) |
| Backend dependency | The main project's FastAPI service must be running and reachable at the configured API URL |

### 9.2 Environment isolation (hard constraint)

`tensorflow-cpu==2.17.0` requires `numpy<2.0` and `protobuf<5.0`; the main project's venv has `numpy>=2.0` (required by current scikit-learn/pandas) and Streamlit `>=1.36` (requires `protobuf>=5.26`). These ranges cannot be satisfied simultaneously in one environment, so the chatbot **must** use its own virtual environment, built from [`chatbot/requirements.txt`](../chatbot/requirements.txt).

### 9.3 Project structure (chatbot)

```text
chatbot/
├── requirements.txt       # isolated env: tensorflow-cpu, nltk, streamlit<1.36, httpx
├── settings.py            # API URL, confidence threshold, top-K default, vocab/seq-length caps
├── nlu_preprocessing.py   # tokenizer, BoW vectorizer, Keras tokenizer/padding
├── nlu.py                 # predict_intent(text, variant) -> (intent, confidence)
├── entities.py            # regex entity extraction
├── dialogue_manager.py    # intent -> API call -> response context
├── responses.py           # template rendering from intents.json
├── api_client.py          # GET/POST helpers, friendly ApiError
├── train.py               # trains + saves both classifier variants
├── streamlit_app.py       # chat UI (default port 8502)
├── data/
│   └── intents.json
├── models/                # intent_simple.keras, intent_lstm.keras, tokenizer.json, ...
└── reports/
    ├── training_report.json
    └── figures/
```

### 9.4 Run commands

```powershell
# one-time, in a separate venv
python -m venv chatbot\.venv
chatbot\.venv\Scripts\python.exe -m pip install -r chatbot\requirements.txt
chatbot\.venv\Scripts\python.exe chatbot\train.py

# ensure the main FastAPI service is already running (port 8000), then:
chatbot\.venv\Scripts\python.exe -m streamlit run chatbot\streamlit_app.py --server.port 8502
```

## 10. Success Criteria

- Both classifier variants load and correctly answer a representative sample of utterances per intent (manual smoke test / `tests/test_chatbot_nlu.py`).
- Entity extraction correctly isolates serial numbers, dates, top-K, vault/pod ids on a representative test set (`tests/test_chatbot_entities.py`).
- Every domain intent reaches the correct API endpoint and renders a sensible answer, including when the API is unreachable (`tests/test_chatbot_dialogue.py`).
- Low-confidence or out-of-scope input always falls back safely, never raises an unhandled exception in the UI.
- The chatbot installs and runs from a clean environment using only `chatbot/requirements.txt`, without modifying the main project's venv.

## 11. Non-Functional Requirements

- **Reproducibility:** fixed seed (42), pinned dependency versions in `chatbot/requirements.txt`.
- **Latency:** intent classification and entity extraction complete well under a second per turn on a laptop CPU; end-to-end latency is otherwise bounded by the FastAPI call.
- **Robustness:** no raw stack traces surfaced to the user; API/network errors degrade to a readable message.
- **Testability:** NLU, entity extraction, and dialogue-handling tests are independent of whether trained model artifacts are present (`tests/test_chatbot_nlu.py` skips cleanly if TensorFlow/NLTK/artifacts are missing).
- **Isolation:** zero shared package versions assumed between the chatbot venv and the main project venv beyond what each explicitly pins.

## 12. System Design (summary)

```text
User text -> tokenizer -> {BoW simple | LSTM} classifier -> (intent, confidence)
User text -> regex entity extraction -> entities
if confidence < threshold: fallback response
else: dialogue_manager.handle(intent, entities) -> GET <FastAPI endpoint> -> context
context -> responses.render(intent, context) -> reply shown in Streamlit chat
```

The chatbot never reads `reports/`, `models/`, or `data/processed/` directly — every domain fact comes from the FastAPI service, so it stays in sync with the same training-serving-skew guarantees already enforced for the dashboard.

## 13. Risks and Mitigations

| Risk | Mitigation |
| --- | --- |
| TensorFlow/numpy/protobuf conflicts with the main venv | Dedicated chatbot virtual environment, documented pins in `chatbot/requirements.txt` |
| Misclassified intent gives a confidently wrong answer | Confidence threshold + fallback; manual review of confusable intent pairs |
| Small, hand-authored training set limits generalisation | Documented as a known limitation; easy to extend `intents.json` with more patterns |
| `count_failures` answered from a capped sample, not a true count | Called out explicitly in this PRD and in responses/docs, not presented as exact |
| API down while chatbot is in use | `ApiError`-wrapped GET/POST, rendered as a friendly message, no crash |
| TensorFlow/NLTK/artifacts missing in a given environment (e.g. CI) | NLU tests skip cleanly rather than failing the whole suite |

## 14. Milestones

| # | Milestone | Done when |
| --- | --- | --- |
| C1 | Intent data authored | `intents.json` covers all planned tags with sufficient example patterns |
| C2 | Preprocessing + both classifiers trained | `training_report.json` and both `.keras` artifacts produced |
| C3 | Entity extraction | Regex extractors pass `tests/test_chatbot_entities.py` |
| C4 | Dialogue management | Every domain intent calls the correct endpoint and handles API errors |
| C5 | Chat UI | Streamlit app runs standalone on port 8502 against a live API |
| C6 | Test coverage | `test_chatbot_nlu.py`, `test_chatbot_entities.py`, `test_chatbot_dialogue.py` pass |

## 15. Open Questions

1. Should `count_failures` call a dedicated, uncapped API endpoint instead of sampling the top-1000 replacement list?
2. Should the confidence threshold be tuned per-intent instead of globally?
3. Is an extension to multi-turn context (e.g., "now show me its history" referring to the previously mentioned drive) in scope for a future version?
4. Should the chatbot be packaged with its own Docker image given the separate virtual environment requirement?

## 16. Relationship to the Gen AI chatbot (`genai_chatbot/`)

A second, separate conversational assistant, `genai_chatbot/`, was added alongside this one —
**not a replacement**; this PRD's rule-based chatbot is unmodified and still fully supported.
It uses the Gemini API (`google-genai`) with function-calling to answer free-form questions
against the same five read-only endpoints this chatbot uses, and automatically falls back to
*this* chatbot's trained classifier (with a visible citation) if Gemini is unavailable. It also
adds LLM-generated plain-English narration buttons to the main dashboard. See the
[LLD](LLD%20—%20Drive%20Failure%20Early-Warning%20System.md), §7a, for the full design; this
PRD itself is not updated to cover it because the two assistants have independent
requirements, scope and milestones.

| | This chatbot (`chatbot/`) | Gen AI chatbot (`genai_chatbot/`) |
| --- | --- | --- |
| NLU | Trained BoW/LSTM classifier + regex entities | Gemini function-calling (free-form text) |
| Responses | Fixed templates only | LLM-generated, grounded in tool-call results |
| Multi-turn memory | No | Yes (session history replayed each turn) |
| Falls back to | N/A | This chatbot, if Gemini is unavailable |
| Dashboard narration | No | Yes (`/narrate/*` endpoints) |
