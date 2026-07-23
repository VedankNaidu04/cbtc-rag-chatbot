"""Unit tests for text cleaning (pdf_service)."""
from __future__ import annotations

from app.services.pdf_service import clean_text


def test_clean_text_removes_blank_and_page_number_lines():
    raw = "Automatic Train Protection\n\n   \n14\nEnsures safe separation.\nPage 15"
    cleaned = clean_text(raw)
    lines = cleaned.splitlines()
    assert "Automatic Train Protection" in lines
    assert "Ensures safe separation." in lines
    assert "14" not in lines
    assert "Page 15" not in lines


def test_clean_text_collapses_whitespace():
    assert clean_text("Zone      Controller") == "Zone Controller"


def test_clean_text_empty_input():
    assert clean_text("") == ""
