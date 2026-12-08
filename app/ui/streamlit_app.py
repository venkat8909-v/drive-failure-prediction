"""Hard-Drive Failure Early-Warning System - Streamlit dashboard home page."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Streamlit Cloud only puts the script folder on sys.path; add the repo root so `app` and `src` import.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st
import yaml

from app.ui.api_client import ApiError, get

st.set_page_config(
    page_title="Hard-Drive Failure Early-Warning System",
    layout="wide",
    page_icon="\U0001f4bd",
)


def _load_config() -> dict:
    config_path = Path("config.yaml")
    if config_path.exists():
        return yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    return {}


_CONFIG = _load_config()

if "api_url" not in st.session_state:
    st.session_state["api_url"] = os.environ.get("API_URL") or _CONFIG.get("api_url", "http://localhost:8000")
if "genai_api_url" not in st.session_state:
    st.session_state["genai_api_url"] = os.environ.get("GENAI_API_URL") or _CONFIG.get(
        "genai_api_url", "http://localhost:8600"
    )

st.title("\U0001f4bd Hard-Drive Failure Early-Warning System")

health = get("/health")
if isinstance(health, ApiError) or not health.get("model_loaded", False):
    st.error("API is not running or the model is not loaded. Start it with: `uvicorn app.api.main:app --reload`")
    if st.button("Retry"):
        st.cache_data.clear()
        st.rerun()
    st.stop()

info = get("/model-info")
replacement_list = get("/replacement-list", params={"top_k": 1000})

flagged_today = len(replacement_list.get("rows", [])) if not isinstance(replacement_list, ApiError) else "N/A"

col1, col2, col3, col4 = st.columns(4)
col1.metric("Drives flagged today", flagged_today)
col2.metric("Threshold", f"{info.get('threshold', 0):.3f}" if info.get("threshold") is not None else "Not frozen")
col3.metric("Model", info.get("model_name", "unknown"))
col4.metric("Training period", info.get("train_period", "unknown"))

st.caption(
    "Data source: Backblaze Drive Stats (backblaze.com/drivestats). "
    "Use the pages in the sidebar to view the replacement list, drive detail, model performance and drift monitor."
)
