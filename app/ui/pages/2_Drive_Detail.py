"""Page 2: drive detail - SMART trends and top contributing features."""

from __future__ import annotations

import sys
from pathlib import Path

# Streamlit Cloud only puts the script folder on sys.path; add the repo root so `app` and `src` import.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd
import plotly.express as px
import streamlit as st

from app.ui.api_client import ApiError, get, get_narrative

st.title("Drive Detail")

replacement_list = get("/replacement-list", params={"top_k": 1000})
options = []
if not isinstance(replacement_list, ApiError):
    options = [row["serial_number"] for row in replacement_list.get("rows", [])]

col1, col2 = st.columns(2)
with col1:
    selected = st.selectbox("Choose a drive from today's list", options=["(none)"] + options)
with col2:
    manual_serial = st.text_input("...or enter a serial number directly")

serial_number = manual_serial.strip() or (selected if selected != "(none)" else None)

if not serial_number:
    st.info("Select a drive or enter a serial number to see its detail.")
    st.stop()

history = get(f"/drives/{serial_number}/history", params={"days": 30})
if isinstance(history, ApiError):
    st.error(f"Could not load history for {serial_number}: {history.message}")
    st.stop()

history_df = pd.DataFrame(history.get("history", []))
if history_df.empty:
    st.info("No history available for this drive.")
else:
    history_df["date"] = pd.to_datetime(history_df["date"])
    smart_cols = [c for c in history_df.columns if c.startswith("smart_")]
    melted = history_df.melt(id_vars="date", value_vars=smart_cols, var_name="attribute", value_name="value")
    fig = px.line(
        melted,
        x="date",
        y="value",
        color="attribute",
        title=f"SMART Trends for {serial_number} (last 30 days)",
        labels={"date": "Date", "value": "Value", "attribute": "SMART attribute"},
    )
    st.plotly_chart(fig, width="stretch")

matching_rows = [r for r in replacement_list.get("rows", []) if r["serial_number"] == serial_number] if not isinstance(replacement_list, ApiError) else []
if matching_rows:
    row = matching_rows[0]
    st.metric("Risk score", f"{row['risk_score']:.3f}")
    st.write("**Top contributing features:**", ", ".join(row.get("top_contributors", [])))

    with st.expander("\U0001f916 Explain this risk with AI"):
        if st.button("Generate explanation", key="explain_risk_btn"):
            narrative = get_narrative(
                "feature-importance",
                {
                    "serial_number": serial_number,
                    "risk_score": row["risk_score"],
                    "top_contributors": row.get("top_contributors", []),
                },
            )
            if isinstance(narrative, ApiError):
                st.warning(f"Could not get AI explanation: {narrative.message}")
            else:
                st.write(narrative)
else:
    st.info("This drive is not in today's top-K replacement list.")
