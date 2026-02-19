"""
Named Entity Recognition using spaCy for speed, then Ollama LLM for enrichment/normalization.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

import httpx
import spacy
from spacy.language import Language

from graphrag.config import settings


# spaCy entity types we care about → normalized type names
ENTITY_TYPE_MAP: dict[str, str] = {
    "PERSON": "PERSON",
    "ORG": "ORG",
    "GPE": "LOC",       # Geopolitical entity → LOC
    "LOC": "LOC",
    "FAC": "LOC",       # Facility → LOC
    "DATE": "DATE",
    "MONEY": "MONEY",
    "CARDINAL": "MISC",
    "PRODUCT": "MISC",
    "LAW": "MISC",
    "EVENT": "MISC",
    "WORK_OF_ART": "MISC",
}

KEPT_TYPES = set(ENTITY_TYPE_MAP.values())


@dataclass
class Entity:
    name: str
    type: str


_nlp: Language | None = None


def _get_nlp() -> Language:
    global _nlp
    if _nlp is None:
        try:
            _nlp = spacy.load("en_core_web_sm")
        except OSError:
            raise RuntimeError(
                "spaCy model not found. Run: uv run python -m spacy download en_core_web_sm"
            )
    return _nlp


def _extract_with_spacy(text: str) -> list[Entity]:
    """Run spaCy NER and return filtered, normalized entities."""
    nlp = _get_nlp()
    # Process in chunks if text is very long (spaCy has a default max length)
    max_chars = 100_000
    if len(text) > max_chars:
        text = text[:max_chars]

    doc = nlp(text)
    seen: set[tuple[str, str]] = set()
    entities: list[Entity] = []

    for ent in doc.ents:
        etype = ENTITY_TYPE_MAP.get(ent.label_)
        if etype is None:
            continue
        name = ent.text.strip()
        if len(name) < 2 or len(name) > 100:
            continue
        key = (name.lower(), etype)
        if key in seen:
            continue
        seen.add(key)
        entities.append(Entity(name=name, type=etype))

    return entities


def _enrich_with_llm(entities: list[Entity], document_title: str) -> list[Entity]:
    """
    Send extracted entities to Ollama for normalization and deduplication.
    Returns a cleaned list of entities.
    """
    if not entities:
        return []

    entity_list = [{"name": e.name, "type": e.type} for e in entities]
    entity_json = json.dumps(entity_list, ensure_ascii=False)

    prompt = f"""You are processing named entities extracted from a scanned document titled: "{document_title}".

The following entities were extracted by an NER model:
{entity_json}

Your task:
1. Remove duplicates and near-duplicates (keep the most complete/correct form)
2. Fix obvious OCR errors in entity names
3. Normalize names to their canonical form
4. Correct entity types if clearly wrong
5. Remove false positives (random numbers, single characters, artifacts)

Valid entity types: PERSON, ORG, DATE, MONEY, LOC, MISC

Return ONLY a JSON array of objects with "name" and "type" keys. No explanation."""

    url = f"{settings.ollama_url.rstrip('/')}/api/chat"
    payload = {
        "model": settings.chat_model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "format": "json",
        "options": {"temperature": 0},
    }

    try:
        with httpx.Client(timeout=settings.ollama_extract_timeout) as client:
            response = client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()

        content = data["message"]["content"]
        # Extract JSON array from response
        raw = json.loads(content)

        enriched: list[Entity] = []
        seen: set[tuple[str, str]] = set()
        for item in raw:
            name = str(item.get("name", "")).strip()
            etype = str(item.get("type", "MISC")).upper().strip()
            if etype not in KEPT_TYPES:
                etype = "MISC"
            if not name or len(name) < 2:
                continue
            key = (name.lower(), etype)
            if key in seen:
                continue
            seen.add(key)
            enriched.append(Entity(name=name, type=etype))
        return enriched

    except Exception:
        # If LLM enrichment fails, fall back to spaCy results
        return entities


def extract_entities(text: str, document_title: str = "") -> list[Entity]:
    """
    Extract and normalize entities from document text.

    Pipeline:
    1. spaCy NER for speed
    2. Ollama LLM for normalization/enrichment

    Args:
        text: The document text to process.
        document_title: Used as context hint for the LLM enrichment step.

    Returns:
        Deduplicated, normalized list of Entity objects.
    """
    spacy_entities = _extract_with_spacy(text)

    # Skip LLM enrichment for very short or empty content
    if len(text.strip()) < 50 or not spacy_entities:
        return spacy_entities

    return _enrich_with_llm(spacy_entities, document_title)
