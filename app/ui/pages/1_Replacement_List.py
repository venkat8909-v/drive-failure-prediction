"""Page 1: today's ranked replacement list."""

from __future__ import annotations

import sys
from pathlib import Path

# Streamlit Cloud only puts the script folder on sys.path; add the repo root so `app` and `src` import.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import datetime as dt

import pandas as pd
import streamlit as st

from app.ui.api_client import ApiError, get

st.title("Replacement List")

col1, col2 = st.columns([1, 2])
with col1:
    selected_date = st.date_input("Date", value=dt.date.today())
with col2:
    top_k = st.slider("Top K", min_value=5, max_value=200, value=50, step=5)

response = get("/replacement-list", params={"date": str(selected_date), "top_k": top_k})

if isinstance(response, ApiError):
    st.warning(f"Could not load the replacement list: {response.message}")
else:
    rows = response.get("rows", [])
    if not rows:
        st.info("No drives in the replacement list for this date.")
    else:
        df = pd.DataFrame(rows)
        threshold_info = get("/model-info")
        threshold = threshold_info.get("threshold") if not isinstance(threshold_info, ApiError) else None

        def _highlight_risky(row: pd.Series) -> list[str]:
            if threshold is not None and row["risk_score"] >= threshold:
                return ["background-color: #ffcccc"] * len(row)
            return [""] * len(row)

        display_cols = ["serial_number", "model", "vault_id", "pod_id", "pod_slot_num", "risk_score", "top_contributors"]
        display_cols = [c for c in display_cols if c in df.columns]
        styled = df[display_cols].style.apply(_highlight_risky, axis=1)
        st.dataframe(styled, width="stretch")

        st.download_button(
            "Download CSV",
            data=df.to_csv(index=False),
            file_name=f"daily_replacement_list_{selected_date}.csv",
            mime="text/csv",
        )
