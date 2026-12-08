"""Page 4: drift monitor - PSI per feature, weekly alert rate and mean predicted probability."""

from __future__ import annotations

import sys
from pathlib import Path

# Streamlit Cloud only puts the script folder on sys.path; add the repo root so `app` and `src` import.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd
import plotly.express as px
import streamlit as st

from app.ui.api_client import ApiError, get, get_narrative

st.title("Drift Monitor")

drift = get("/drift-status")
if isinstance(drift, ApiError):
    st.warning(f"Could not load drift status: {drift.message}")
    st.stop()

status = drift.get("status", "unknown")
reason = drift.get("reason", "")
banner_color = {"stable": "green", "warning": "orange", "retrain": "red"}.get(status, "gray")
st.markdown(
    f"<div style='padding:1rem;border-radius:0.5rem;background-color:{banner_color};color:white;'>"
    f"<b>Status: {status.upper()}</b> - {reason}</div>",
    unsafe_allow_html=True,
)

psi_table = pd.DataFrame(drift.get("psi_table", []))
if not psi_table.empty:
    fig = px.bar(psi_table, x="feature", y="psi", title="Population Stability Index by Feature")
    threshold = psi_table["psi"].quantile(0.0)  # placeholder if threshold not supplied
    fig.add_hline(y=0.2, line_dash="dash", line_color="red", annotation_text="PSI threshold")
    st.plotly_chart(fig, width="stretch")
else:
    st.info("No PSI table available yet. Run `python -m src.monitor` first.")

st.markdown(
    "**What is PSI?** The Population Stability Index measures how much a feature's distribution "
    "has shifted compared to training data. A higher PSI means the live data looks less like what "
    "the model was trained on, which can mean its predictions are less reliable."
)

with st.expander("\U0001f916 Explain drift with AI"):
    if st.button("Generate explanation", key="explain_drift_btn"):
        narrative = get_narrative("drift", {"status": status, "reason": reason, "psi_table": drift.get("psi_table", [])})
        if isinstance(narrative, ApiError):
            st.warning(f"Could not get AI explanation: {narrative.message}")
        else:
            st.write(narrative)
