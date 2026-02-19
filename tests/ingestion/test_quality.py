"""
Tests for graphrag.ingestion.quality — all pure, no mocks required.
"""
import pytest

from graphrag.ingestion.quality import text_quality_score, select_best_text


# ---------------------------------------------------------------------------
# text_quality_score
# ---------------------------------------------------------------------------

def test_empty_returns_zero():
    assert text_quality_score("") == 0.0
    assert text_quality_score("hi") == 0.0  # < 20 chars
    assert text_quality_score("   ") == 0.0


def test_clean_prose_scores_high():
    prose = (
        "The quick brown fox jumps over the lazy dog. "
        "This is a perfectly normal English sentence with good prose quality."
    )
    score = text_quality_score(prose)
    assert score >= 0.80, f"Expected >= 0.80, got {score}"


def test_ocr_garbage_scores_low():
    garbage = "l33t $p34k h4x0r @@## $$ %% ^^ && ** !!! ??? /// \\\\\\ |||"
    score = text_quality_score(garbage)
    assert score <= 0.60, f"Expected <= 0.60, got {score}"


def test_all_digits_scores_lower_than_prose():
    prose = "The quick brown fox jumps over the lazy dog and runs away fast."
    digits = "1234567890 0987654321 1122334455 6677889900 1234512345 6789067890"
    prose_score = text_quality_score(prose)
    digits_score = text_quality_score(digits)
    assert digits_score < prose_score


def test_control_chars_penalised():
    clean = "This is a normal sentence with good content and readable text."
    dirty = clean + "\x00\x01\x02\x03\x04\x05\x06\x07\x08\x09\x0b\x0c\x0e\x0f" * 5
    clean_score = text_quality_score(clean)
    dirty_score = text_quality_score(dirty)
    assert dirty_score < clean_score


# ---------------------------------------------------------------------------
# select_best_text
# ---------------------------------------------------------------------------

def test_select_prefers_paperless_on_tie():
    paperless = "The quick brown fox jumps over the lazy dog and runs far away."
    # ocr_text with same quality
    ocr = "The quick brown fox jumps over the lazy dog and runs far away."
    text, source, p_score, o_score = select_best_text(paperless, ocr, min_gain=0.05)
    assert source == "paperless"
    assert text == paperless


def test_select_picks_ocr_when_better():
    # paperless is garbage, ocr is clean prose
    paperless = "l33t $p34k @@## $$ %% ^^ && ** !!! ??? /// \\\\\\ ||| xyz abc def"
    ocr = (
        "This is a very clean and well-written document with excellent prose quality. "
        "All words are properly spelled and the text reads naturally without any errors."
    )
    text, source, p_score, o_score = select_best_text(paperless, ocr, min_gain=0.05)
    assert source == "vision_ocr"
    assert text == ocr


def test_select_ignores_empty_ocr():
    paperless = "Normal document text that is perfectly fine for use."
    text, source, _, _ = select_best_text(paperless, "", min_gain=0.05)
    assert source == "paperless"
    assert text == paperless


def test_select_ignores_whitespace_only_ocr():
    paperless = "Normal document text that is perfectly fine for use."
    text, source, _, _ = select_best_text(paperless, "   \n  ", min_gain=0.05)
    assert source == "paperless"
    assert text == paperless


def test_scores_returned():
    paperless = "The quick brown fox jumps over the lazy dog and is running."
    ocr = "l33t $p34k @@## $$ %% ^^ && ** !!! ??? ||| garbage noise random chars"
    chosen_text, source, p_score, o_score = select_best_text(paperless, ocr)
    assert isinstance(p_score, float)
    assert isinstance(o_score, float)
    assert 0.0 <= p_score <= 1.0
    assert 0.0 <= o_score <= 1.0
    assert source == "paperless"
