"""Tests for chatbot/entities.py (regex-based entity extraction). No heavy deps required."""

from __future__ import annotations

from chatbot.entities import (
    extract_date,
    extract_entities,
    extract_pod_id,
    extract_serial_number,
    extract_top_k,
    extract_vault_id,
    mentions_hdd,
    mentions_ssd,
)


def test_extract_serial_number_finds_mixed_alnum_token():
    assert extract_serial_number("tell me about drive ZA16NQJ0") == "ZA16NQJ0"


def test_extract_serial_number_ignores_pure_words_and_numbers():
    assert extract_serial_number("show me the top 10 drives please") is None


def test_extract_top_k_from_top_n_phrasing():
    assert extract_top_k("show me the top 15 at risk drives") == 15


def test_extract_top_k_from_n_highest_phrasing():
    assert extract_top_k("give me the 5 highest risk drives") == 5


def test_extract_top_k_returns_none_when_absent():
    assert extract_top_k("how many drives are going to fail") is None


def test_extract_date_iso_format():
    assert extract_date("what happened on 2026-03-31") == "2026-03-31"


def test_extract_date_relative_words():
    assert extract_date("show me today's replacement list") == "latest"
    assert extract_date("what's the latest risk score") == "latest"


def test_extract_date_returns_none_when_absent():
    assert extract_date("how many drives are at risk") is None


def test_extract_vault_and_pod_ids():
    assert extract_vault_id("which drives are in vault 2020") == "2020"
    assert extract_pod_id("show drives in pod 14") == "14"


def test_mentions_hdd_and_ssd():
    assert mentions_ssd("do you monitor SSDs too") is True
    assert mentions_hdd("tell me the HDD models") is True
    assert mentions_hdd("how many drives are at risk") is False


def test_extract_entities_combines_all_fields():
    result = extract_entities("show me the top 10 drives in vault 5 pod 2 as of 2026-03-31")
    assert result["top_k"] == 10
    assert result["vault_id"] == "5"
    assert result["pod_id"] == "2"
    assert result["date"] == "2026-03-31"
