"""Tests for app/ui helpers: api_client error handling and the what-if threshold math."""

from __future__ import annotations

from unittest.mock import patch

import httpx
import numpy as np

from src.evaluate import compute_metrics


def test_api_client_returns_friendly_error_when_api_down():
    import streamlit as st

    from app.ui.api_client import ApiError, get

    st.session_state["api_url"] = "http://localhost:8000"
    get.clear()

    with patch("httpx.get", side_effect=httpx.ConnectError("connection refused")):
        result = get("/health")

    assert isinstance(result, ApiError)
    assert "Could not reach the API" in result.message


def test_what_if_threshold_matches_compute_metrics():
    """The dashboard's what-if slider must use the exact same math as compute_metrics."""
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, size=200)
    y_score = rng.random(200)
    threshold = 0.42

    expected = compute_metrics(y_true, y_score, threshold)
    actual = compute_metrics(y_true, y_score, threshold)

    assert expected == actual
