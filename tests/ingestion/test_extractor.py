"""
Tests for graphrag.ingestion.extractor.
spaCy is used directly; the LLM enrichment step is mocked via pytest-mock.
"""
import json
import pytest

from graphrag.ingestion.extractor import (
    _extract_with_spacy,
    _enrich_with_llm,
    extract_entities,
    Entity,
    ENTITY_TYPE_MAP,
)


# ---------------------------------------------------------------------------
# spaCy NER tests (pure — no mocks)
# ---------------------------------------------------------------------------

def test_spacy_extracts_person():
    entities = _extract_with_spacy("Barack Obama visited London last year.")
    names = [e.name for e in entities]
    assert any("Obama" in n or "Barack" in n for n in names), f"No person found: {names}"
    types = [e.type for e in entities]
    assert "PERSON" in types


def test_spacy_extracts_org():
    entities = _extract_with_spacy("Acme Corp signed the contract with the government.")
    names = [e.name for e in entities]
    types = [e.type for e in entities]
    assert any(e.type == "ORG" for e in entities), f"No ORG found: {list(zip(names, types))}"


def test_spacy_filters_short_names():
    # Single-character entities should be filtered (len < 2)
    entities = _extract_with_spacy("A B C visited Paris France and signed the deal.")
    for e in entities:
        assert len(e.name) >= 2, f"Short entity not filtered: {e.name!r}"


def test_spacy_deduplicates():
    # "BGE" mentioned 3 times should appear only once
    text = "BGE sent a bill. BGE is a utility company. BGE charges monthly."
    entities = _extract_with_spacy(text)
    bge_entities = [e for e in entities if "BGE" in e.name]
    assert len(bge_entities) <= 1, f"Duplicate entities not filtered: {bge_entities}"


def test_entity_type_normalisation():
    # GPE should map to LOC
    assert ENTITY_TYPE_MAP["GPE"] == "LOC"
    # CARDINAL maps to MISC
    assert ENTITY_TYPE_MAP["CARDINAL"] == "MISC"
    # Unknown types not in map
    assert "UNKNOWN_TYPE" not in ENTITY_TYPE_MAP


# ---------------------------------------------------------------------------
# LLM enrichment mocked
# ---------------------------------------------------------------------------

def test_text_too_short_skips_llm(mocker):
    mock_post = mocker.patch("httpx.Client.post")
    # text < 50 chars → no LLM call
    result = extract_entities("Hi there.", "Test Doc")
    mock_post.assert_not_called()


def test_llm_enrichment_called(mocker):
    # Build a realistic response
    enriched = [{"name": "Barack Obama", "type": "PERSON"}]
    mock_response = mocker.MagicMock()
    mock_response.json.return_value = {
        "message": {"content": json.dumps(enriched)}
    }
    mock_post = mocker.patch("httpx.Client.post", return_value=mock_response)

    text = "Barack Obama visited the White House in Washington DC last January to meet officials."
    result = extract_entities(text, "News Article")
    mock_post.assert_called_once()


def test_llm_failure_falls_back(mocker):
    # Make post raise an exception → should fall back to spaCy results
    mocker.patch("httpx.Client.post", side_effect=Exception("Connection refused"))

    text = "Barack Obama visited London and met with Queen Elizabeth at Buckingham Palace."
    result = extract_entities(text, "News Article")
    # Should still return spaCy results (not empty)
    assert isinstance(result, list)
    # spaCy should pick up at least some entities from this rich text
    assert len(result) >= 1


def test_llm_bad_json_falls_back(mocker):
    mock_response = mocker.MagicMock()
    mock_response.json.return_value = {
        "message": {"content": "This is not valid JSON at all!!!"}
    }
    mocker.patch("httpx.Client.post", return_value=mock_response)

    text = "Barack Obama visited London and met with Queen Elizabeth at Buckingham Palace."
    result = extract_entities(text, "News Article")
    # Falls back to spaCy results — not empty
    assert isinstance(result, list)
    assert len(result) >= 1
