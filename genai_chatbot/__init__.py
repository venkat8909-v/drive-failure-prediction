"""Standalone Gemini-powered Gen AI chatbot + dashboard-narration service.

Fully independent from chatbot/ (the legacy TensorFlow/regex chatbot) and from app/ (the main
prediction API + dashboard) - this package only ever talks to them over HTTP or, for the
fallback path, by importing chatbot/'s already-trained artifacts read-only.
"""
