"""Standalone Streamlit chat UI for the Gemini-powered Gen AI chatbot. Separate app/port from
both the main dashboard (8501) and the legacy rule-based chatbot (8502).

Run with: streamlit run genai_chatbot/streamlit_app.py --server.port 8503
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx
import streamlit as st

from genai_chatbot import settings

st.set_page_config(page_title="Drive Failure Gen AI Chatbot", page_icon="\u2728", layout="wide")

st.title("\u2728 Drive Failure Gen AI Chatbot (Gemini)")
st.caption(
    "An LLM-powered assistant that answers using Gemini function-calling against the same "
    "read-only prediction API as the rest of this project. If Gemini is unavailable, it falls "
    "back to the legacy TensorFlow intent classifier - every answer is clearly labeled with its "
    "source and cites the data it used."
)

if "genai_api_url" not in st.session_state:
    st.session_state["genai_api_url"] = settings.DEFAULT_GENAI_API_URL
if "genai_history" not in st.session_state:
    st.session_state["genai_history"] = []
if "genai_messages" not in st.session_state:
    st.session_state["genai_messages"] = []

with st.sidebar:
    st.session_state["genai_api_url"] = st.text_input("Gen AI API URL", value=st.session_state["genai_api_url"])
    if st.button("Clear conversation"):
        st.session_state["genai_history"] = []
        st.session_state["genai_messages"] = []
        st.rerun()

for message in st.session_state["genai_messages"]:
    with st.chat_message("user" if message["role"] == "user" else "assistant"):
        st.markdown(message["text"])
        if message.get("citations"):
            st.caption(" | ".join(message["citations"]))
        if message.get("source") in ("fallback", "fallback_unavailable"):
            st.warning("Answered by the legacy TensorFlow classifier (Gemini unavailable).")

user_message = st.chat_input("Ask about at-risk drives, model info, drift, or performance...")
if user_message:
    st.session_state["genai_messages"].append({"role": "user", "text": user_message})
    with st.chat_message("user"):
        st.markdown(user_message)

    try:
        response = httpx.post(
            f"{st.session_state['genai_api_url']}/chat",
            json={"message": user_message, "history": st.session_state["genai_history"]},
            timeout=settings.REQUEST_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        payload = response.json()
    except httpx.RequestError as exc:
        payload = {
            "answer": f"Could not reach the Gen AI service at {st.session_state['genai_api_url']}: {exc}",
            "citations": [],
            "source": "error",
            "history": st.session_state["genai_history"],
        }
    except httpx.HTTPStatusError as exc:
        payload = {
            "answer": f"Gen AI service error: {exc.response.status_code}",
            "citations": [],
            "source": "error",
            "history": st.session_state["genai_history"],
        }

    st.session_state["genai_history"] = payload.get("history", st.session_state["genai_history"])
    with st.chat_message("assistant"):
        st.markdown(payload["answer"])
        if payload.get("citations"):
            st.caption(" | ".join(payload["citations"]))
        if payload.get("source") in ("fallback", "fallback_unavailable"):
            st.warning("Answered by the legacy TensorFlow classifier (Gemini unavailable).")
    st.session_state["genai_messages"].append(
        {
            "role": "model",
            "text": payload["answer"],
            "citations": payload.get("citations", []),
            "source": payload.get("source"),
        }
    )
