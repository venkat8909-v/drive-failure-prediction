"""Page 3: model performance - validation/test metrics and a what-if threshold slider."""

from __future__ import annotations

import sys
from pathlib import Path

# Streamlit Cloud only puts the script folder on sys.path; add the repo root so `app` and `src` import.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.ui.api_client import ApiError, get, get_narrative
from src.evaluate import compute_metrics, confusion_values

st.title("Model Performance")

perf = get("/performance")
if isinstance(perf, ApiError):
    st.error(f"Could not load performance data: {perf.message}")
    st.stop()

val_metrics = perf.get("validation_metrics", {})
test_metrics = perf.get("test_metrics")

st.subheader("Validation metrics")
st.caption("Used to choose the threshold. Still adjustable with the what-if slider below.")
st.json(
    {
        "threshold": val_metrics.get("threshold"),
        "precision": val_metrics.get("precision"),
        "recall": val_metrics.get("recall"),
        "total_cost": val_metrics.get("total_cost"),
        "alerts_per_day": val_metrics.get("alerts_per_day"),
    }
)

if test_metrics:
    st.subheader("Test metrics - Final, not adjustable")
    st.caption("The test set is evaluated exactly once. This threshold is frozen and cannot be changed here.")
    st.json(test_metrics.get("test_metrics", test_metrics))
else:
    st.info("Test set has not been evaluated yet (run `python -m src.threshold --step test`).")

with st.expander("\U0001f916 Summarize performance with AI"):
    if st.button("Generate summary", key="explain_perf_btn"):
        narrative = get_narrative("performance", {"validation_metrics": val_metrics, "test_metrics": test_metrics})
        if isinstance(narrative, ApiError):
            st.warning(f"Could not get AI summary: {narrative.message}")
        else:
            st.write(narrative)

validation_scores = perf.get("validation_scores")
if not validation_scores:
    st.warning("No validation scores available for the what-if threshold slider.")
    st.stop()

scores_df = pd.DataFrame(validation_scores)
y_true = scores_df["label_30d"].to_numpy()
y_score = scores_df["score"].to_numpy()

st.subheader("What-if threshold")
st.caption(
    "Move the slider to see precision, recall, F1 and total cost at a different threshold, "
    "computed on the SAME validation scores with the SAME math as src/evaluate.py's compute_metrics."
)
threshold = st.slider("Threshold", min_value=0.0, max_value=1.0, value=float(val_metrics.get("threshold", 0.5)), step=0.01)

metrics = compute_metrics(y_true, y_score, threshold)
cm = confusion_values(y_true, y_score, threshold)
total_cost = cm["FN"] * perf["cost_missed_failure"] + cm["FP"] * perf["cost_false_alarm"]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Precision", f"{metrics['precision']:.3f}")
col2.metric("Recall", f"{metrics['recall']:.3f}")
col3.metric("F1", f"{metrics['f1']:.3f}")
col4.metric("Total cost", f"\u20b9{total_cost:,.0f}")
st.caption("Precision: of drives flagged, how many actually failed within 30 days.")
st.caption("Recall: of drives that failed within 30 days, how many were flagged in time.")

fig = go.Figure(
    data=go.Heatmap(
        z=[[cm["TN"], cm["FP"]], [cm["FN"], cm["TP"]]],
        x=["Predicted healthy", "Predicted failing"],
        y=["Actually healthy", "Actually failing"],
        text=[[cm["TN"], cm["FP"]], [cm["FN"], cm["TP"]]],
        texttemplate="%{text}",
        colorscale="Blues",
    )
)
fig.update_layout(title="Confusion Matrix (validation, what-if threshold)")
st.plotly_chart(fig, width="stretch")
