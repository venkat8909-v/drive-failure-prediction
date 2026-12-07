"""Regex/rule-based entity extraction for the chatbot (deliberately not spaCy/NER - keeps the
'traditional NLP' teaching scope and these entity shapes are simple enough for plain regex).
"""

from __future__ import annotations

import re

_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_TOP_K_RE = re.compile(r"\btop\s*[-]?\s*(\d+)\b|\b(\d+)\s+(?:most|highest|riskiest|top)\b", re.IGNORECASE)
_VAULT_RE = re.compile(r"\bvault\s*(?:id)?\s*#?\s*(\d+)\b", re.IGNORECASE)
_POD_RE = re.compile(r"\bpod\s*(?:id)?\s*#?\s*(\d+)\b", re.IGNORECASE)
_RELATIVE_DATE_WORDS = {"today", "latest", "now", "current", "most recent"}

# A serial number here is a mixed letters+digits token, 6-20 chars - not a pure word or pure number.
_CANDIDATE_TOKEN_RE = re.compile(r"\b[A-Za-z0-9]{6,20}\b")


def extract_serial_number(text: str) -> str | None:
    """Return the first alphanumeric token that looks like a drive serial number, if any."""
    for token in _CANDIDATE_TOKEN_RE.findall(text):
        has_digit = any(c.isdigit() for c in token)
        has_letter = any(c.isalpha() for c in token)
        if has_digit and has_letter:
            return token
    return None


def extract_top_k(text: str) -> int | None:
    """Return the requested count, e.g. 'top 10' or '5 highest risk' -> 10 / 5."""
    match = _TOP_K_RE.search(text)
    if not match:
        return None
    value = match.group(1) or match.group(2)
    return int(value) if value else None


def extract_date(text: str) -> str | None:
    """Return an explicit ISO date, or 'latest' for relative phrases like 'today'/'latest'."""
    match = _ISO_DATE_RE.search(text)
    if match:
        return match.group(1)
    lowered = text.lower()
    if any(word in lowered for word in _RELATIVE_DATE_WORDS):
        return "latest"
    return None


def extract_vault_id(text: str) -> str | None:
    match = _VAULT_RE.search(text)
    return match.group(1) if match else None


def extract_pod_id(text: str) -> str | None:
    match = _POD_RE.search(text)
    return match.group(1) if match else None


def mentions_ssd(text: str) -> bool:
    return "ssd" in text.lower()


def mentions_hdd(text: str) -> bool:
    lowered = text.lower()
    return "hdd" in lowered or "hard drive" in lowered or "hard disk" in lowered


def extract_entities(text: str) -> dict:
    """Extract all supported entities from one user utterance."""
    return {
        "serial_number": extract_serial_number(text),
        "top_k": extract_top_k(text),
        "date": extract_date(text),
        "vault_id": extract_vault_id(text),
        "pod_id": extract_pod_id(text),
        "mentions_ssd": mentions_ssd(text),
        "mentions_hdd": mentions_hdd(text),
    }
