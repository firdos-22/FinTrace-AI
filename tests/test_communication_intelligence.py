"""Pytest suite for FairGuard AI Phase 6 communication_intelligence module."""

from pathlib import Path
import sys

import pytest

# Ensure workspace root is importable when pytest runs from any cwd
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from communication_intelligence import (
    analyze_communication,
    mask_sensitive_text,
)


EXPECTED_KEYS = {
    "original_text",
    "input_valid",
    "spam_probability",
    "spam_risk_level",
    "detected_indicators",
    "evidence_snippets",
    "indicator_count",
    "heuristic_review_level",
    "explanation",
    "recommended_action",
    "limitations",
}


def test_output_schema_and_valid_normal_input():
    msg = "Your monthly statement is ready in your online portal."
    result = analyze_communication(msg)

    assert set(result.keys()) == EXPECTED_KEYS
    assert result["input_valid"] is True
    assert result["original_text"] == msg
    assert isinstance(result["spam_probability"], float)
    assert 0.0 <= result["spam_probability"] <= 1.0
    assert result["spam_risk_level"] in {"LOW", "MEDIUM", "HIGH"}
    assert result["detected_indicators"] == []
    assert result["indicator_count"] == 0
    assert result["heuristic_review_level"] in {
        "NO_OBVIOUS_INDICATOR",
        "REVIEW_RECOMMENDED",
        "PRIORITY_HUMAN_REVIEW",
    }
    assert isinstance(result["explanation"], str) and result["explanation"]
    assert isinstance(result["limitations"], list) and len(result["limitations"]) >= 3


def test_empty_input():
    result = analyze_communication("")

    assert set(result.keys()) == EXPECTED_KEYS
    assert result["input_valid"] is False
    assert result["spam_probability"] is None
    assert result["spam_risk_level"] is None
    assert result["detected_indicators"] == []
    assert result["evidence_snippets"] == []
    assert result["indicator_count"] == 0
    assert result["heuristic_review_level"] == "INVALID_INPUT"
    assert result["recommended_action"] == "provide valid input"


def test_whitespace_only_input():
    result = analyze_communication("   \t\n  ")

    assert set(result.keys()) == EXPECTED_KEYS
    assert result["input_valid"] is False
    assert result["spam_probability"] is None
    assert result["spam_risk_level"] is None
    assert result["indicator_count"] == 0
    assert result["heuristic_review_level"] == "INVALID_INPUT"


def test_indicator_extraction_and_priority_review():
    msg = (
        "This is from the cyber cell department. An arrest warrant will be issued "
        "unless you transfer Rs. 25,000 immediately. Do not tell anyone about this."
    )
    result = analyze_communication(msg)

    assert result["input_valid"] is True
    assert 0.0 <= result["spam_probability"] <= 1.0
    assert "impersonation_claim" in result["detected_indicators"]
    assert "threats_or_coercion" in result["detected_indicators"]
    assert "money_transfer_request" in result["detected_indicators"]
    assert "secrecy_or_isolation_language" in result["detected_indicators"]
    assert result["indicator_count"] == len(result["detected_indicators"])
    assert len(result["evidence_snippets"]) >= 1
    assert result["heuristic_review_level"] == "PRIORITY_HUMAN_REVIEW"
    assert result["recommended_action"] == "priority human review"


def test_masking_behavior_in_helper_and_evidence_snippets():
    raw = (
        "Share your OTP 482910 and email user@example.com or call +91-9876543210 "
        "and click https://bit.ly/fake-verify immediately."
    )
    masked = mask_sensitive_text(raw)
    assert "482910" not in masked
    assert "user@example.com" not in masked
    assert "9876543210" not in masked
    assert "https://bit.ly/fake-verify" not in masked
    assert "[OTP_REDACTED]" in masked
    assert "[EMAIL_REDACTED]" in masked
    assert "[PHONE_REDACTED]" in masked
    assert "[URL_REDACTED]" in masked

    result = analyze_communication(raw)
    # Original text preserved in dict for caller, never masked before ML inference
    assert result["original_text"] == raw
    combined_snippets = " ".join(item["snippet"] for item in result["evidence_snippets"])
    assert "482910" not in combined_snippets
    assert "https://bit.ly/fake-verify" not in combined_snippets


def test_harmless_educational_example_not_overflagged():
    msg = (
        "Educational tip: Never share your OTP or click suspicious links claiming "
        "your bank account will be blocked. Report phishing messages to your bank."
    )
    result = analyze_communication(msg)

    assert result["input_valid"] is True
    assert 0.0 <= result["spam_probability"] <= 1.0
    assert result["detected_indicators"] == []
    assert result["indicator_count"] == 0


def test_no_raw_text_written_to_disk(tmp_path, monkeypatch):
    unique_marker = "SYNTHETIC_UNIQUE_MARKER_FAIRGUARD_994411"
    msg = f"Please share your OTP 123456 regarding {unique_marker}."

    monkeypatch.chdir(tmp_path)
    before_files = set(tmp_path.rglob("*"))
    result = analyze_communication(msg)
    after_files = set(tmp_path.rglob("*"))

    assert result["input_valid"] is True
    assert after_files == before_files
    for file_path in after_files:
        if file_path.is_file():
            assert unique_marker not in file_path.read_text(encoding="utf-8", errors="ignore")
