"""Standalone Streamlit chat UI for the traditional NLP/DL chatbot (no LLM). Separate app/port
from the main dashboard - run with: streamlit run chatbot/streamlit_app.py --server.port 8502
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chatbot import dialogue_manager, entities as entity_extractor, responses, settings  # noqa: E402

st.set_page_config(
    page_title="Drive Failure Chatbot (Traditional NLP, no LLM)",
    page_icon="\U0001f916",
    layout="wide",
)

try:
    from chatbot import nlu
except ImportError:
    st.error(
        "tensorflow/nltk are not installed. Run `pip install -r chatbot/requirements.txt` "
        "then `python chatbot/train.py` before using this app."
    )
    st.stop()

if not nlu.artifacts_available():
    st.error("No trained intent model found. Run `python chatbot/train.py` first to create chatbot/models/.")
    st.stop()

st.title("\U0001f916 Hard-Drive Failure Chatbot")
st.caption(
    "A **traditional NLP + deep learning** chatbot — bag-of-words/TF-IDF + Dense NN or "
    "Embedding + LSTM for intent classification, regex for entity extraction, and template-based "
    "responses. No LLM, no generative text: every step below is visible and explainable."
)

with st.sidebar:
    st.header("Settings")
    api_url = st.text_input("API URL", value=settings.DEFAULT_API_URL)
    variant = st.radio(
        "Intent classifier variant",
        options=["simple", "lstm"],
        format_func=lambda v: "Simple: Bag-of-words + Dense NN" if v == "simple" else "Advanced: Embedding + LSTM",
    )
    confidence_threshold = st.slider("Confidence threshold", 0.0, 1.0, settings.DEFAULT_CONFIDENCE_THRESHOLD, 0.05)
    if st.button("Clear conversation"):
        st.session_state["messages"] = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state["messages"] = []

for message in st.session_state["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("debug"):
            with st.expander("Debug: intent, entities, raw result"):
                st.json(message["debug"])

user_input = st.chat_input("Ask about drive failure risk, a specific drive, model performance, drift status...")
if user_input:
    st.session_state["messages"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    intent, confidence = nlu.predict_intent(user_input, variant=variant)
    extracted = entity_extractor.extract_entities(user_input)

    if confidence < confidence_threshold:
        reply = responses.FALLBACK_LOW_CONFIDENCE
        context = {"ok": False, "error": "confidence below threshold"}
    else:
        context = dialogue_manager.handle(intent, extracted, api_url)
        reply = responses.render(intent, context)

    debug_info = {
        "variant": variant,
        "predicted_intent": intent,
        "confidence": round(confidence, 4),
        "entities": extracted,
        "result": context,
    }
    st.session_state["messages"].append({"role": "assistant", "content": reply, "debug": debug_info})
    with st.chat_message("assistant"):
        st.markdown(reply)
        with st.expander("Debug: intent, entities, raw result"):
            st.json(debug_info)
