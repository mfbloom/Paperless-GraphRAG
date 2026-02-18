"""
Text quality scoring and source selection.

Used to compare Paperless-ngx OCR text against vision-LLM OCR text
and pick the higher-quality source for indexing.
"""
from __future__ import annotations

import string


def text_quality_score(text: str) -> float:
    """
    Score text quality on a 0.0–1.0 scale using heuristics.

    Higher is better. Three equally-weighted components:

    - alpha_ratio     (0.50 weight) — proportion of alphabetic characters.
                      Good prose is mostly letters. Garbage OCR has lots of
                      digits, symbols, and noise chars.
    - word_quality    (0.30 weight) — proportion of whitespace-delimited
                      tokens whose stripped length is 2–20 chars.
                      Filters single-char OCR noise and run-together words.
    - printable_ratio (0.20 weight) — proportion of chars in the printable
                      ASCII + whitespace set. Penalises replacement chars,
                      control codes, and other binary garbage.

    Returns 0.0 for empty or very short text.
    """
    stripped = text.strip()
    if len(stripped) < 20:
        return 0.0

    total = len(stripped)

    # Component 1: alphabetic character ratio
    alpha_count = sum(c.isalpha() for c in stripped)
    alpha_ratio = alpha_count / total

    # Component 2: word length quality
    words = stripped.split()
    if words:
        _punct = set(string.punctuation)
        good = sum(
            1 for w in words
            if 2 <= len(w.strip("".join(_punct))) <= 20
        )
        word_quality = good / len(words)
    else:
        word_quality = 0.0

    # Component 3: printable ratio (ASCII printable + whitespace)
    printable = set(string.printable)
    printable_count = sum(1 for c in stripped if c in printable)
    printable_ratio = printable_count / total

    score = (
        0.50 * alpha_ratio
        + 0.30 * word_quality
        + 0.20 * printable_ratio
    )
    return round(min(max(score, 0.0), 1.0), 4)


def select_best_text(
    paperless_text: str,
    ocr_text: str,
    min_gain: float = 0.05,
) -> tuple[str, str, float, float]:
    """
    Choose the higher-quality text source.

    The Paperless text is preferred unless the vision OCR score exceeds it
    by at least `min_gain` (default 5 percentage points). This avoids
    switching to OCR when the difference is noise.

    Returns:
        (chosen_text, source_label, paperless_score, ocr_score)
        source_label is "paperless" or "vision_ocr"
    """
    p_score = text_quality_score(paperless_text)
    o_score = text_quality_score(ocr_text)

    if ocr_text.strip() and o_score >= p_score + min_gain:
        return ocr_text, "vision_ocr", p_score, o_score

    return paperless_text, "paperless", p_score, o_score
