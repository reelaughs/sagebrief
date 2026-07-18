from __future__ import annotations

import copy

import pytest
from pydantic import ValidationError

from sagebrief.models import Briefing, DocumentClassification, SectionExtract
from sagebrief.pdf import extract_pdf_pages
from sagebrief.validation import BriefingValidationError, load_json, validate_briefing_payload


def test_valid_fixture_loads_with_application_context(fixtures_dir):
    payload = load_json(fixtures_dir / "valid_briefing.json")
    extracted = extract_pdf_pages(fixtures_dir / "minimal.pdf")

    briefing = validate_briefing_payload(
        payload,
        pages=extracted.pages,
        filename=extracted.filename,
        page_count=extracted.page_count,
    )

    assert briefing.template.id == "stablecoin_system"
    assert len(briefing.discussion_questions) == 5


def test_model_rejects_true_validation_flags_without_application_context(fixtures_dir):
    payload = load_json(fixtures_dir / "valid_briefing.json")

    with pytest.raises(ValidationError, match="application validation code"):
        Briefing.model_validate(payload)


def test_unknown_fields_are_rejected(fixtures_dir):
    payload = load_json(fixtures_dir / "valid_briefing.json")
    payload["overview"]["extra"] = "nope"
    extracted = extract_pdf_pages(fixtures_dir / "minimal.pdf")

    with pytest.raises(BriefingValidationError):
        validate_briefing_payload(
            payload,
            pages=extracted.pages,
            filename=extracted.filename,
            page_count=extracted.page_count,
        )


def test_duplicate_ids_and_dangling_citations_are_rejected(fixtures_dir):
    payload = load_json(fixtures_dir / "valid_briefing.json")
    payload["actors"][1]["id"] = payload["actors"][0]["id"]
    payload["claims"][0]["citation_ids"] = ["ev_999"]
    extracted = extract_pdf_pages(fixtures_dir / "minimal.pdf")

    with pytest.raises(BriefingValidationError, match="duplicate|unresolved"):
        validate_briefing_payload(
            payload,
            pages=extracted.pages,
            filename=extracted.filename,
            page_count=extracted.page_count,
        )


def test_exactly_five_discussion_questions_are_required(fixtures_dir):
    payload = load_json(fixtures_dir / "valid_briefing.json")
    payload["discussion_questions"] = payload["discussion_questions"][:4]
    extracted = extract_pdf_pages(fixtures_dir / "minimal.pdf")

    with pytest.raises(BriefingValidationError):
        validate_briefing_payload(
            payload,
            pages=extracted.pages,
            filename=extracted.filename,
            page_count=extracted.page_count,
        )


def test_stablecoin_classification_maps_to_stablecoin_template():
    classification = DocumentClassification(
        document_type="whitepaper",
        purpose="Explain a stablecoin system and its reserve and redemption design.",
        structure_summary="Actors, reserves, mechanisms, risks, and glossary.",
    )

    assert classification.domain == "stablecoin"
    assert classification.template_id == "stablecoin_system"


def test_unsupported_domain_is_rejected():
    with pytest.raises(ValidationError, match="only stablecoin"):
        DocumentClassification(
            domain="other_technical",
            document_type="paper",
            purpose="Explain a non stablecoin technical system in enough detail for testing.",
            structure_summary="Actors, mechanisms, risks, and glossary.",
        )


def test_section_extract_accepts_doubleword_document_profile():
    extract = SectionExtract.model_validate(
        {
            "chunk_id": "chunk_001",
            "pages": [1],
            "document_profile": {
                "document_type": "working paper",
                "purpose": "Explain stablecoin mechanisms and risks for policy-oriented review.",
                "structure_summary": "Opening context, model assumptions, mechanism, risks, and implications.",
                "page": 1,
                "quote": "This paper studies stablecoin mechanisms and risks for policy review.",
            },
            "actors": [],
            "claims": [],
            "mechanisms": [],
            "evidence": [],
            "assumptions": [],
            "risks": [],
            "metrics": [],
            "uncertainties": [],
            "glossary_terms": [],
        }
    )

    assert extract.document_profile is not None
    assert extract.document_profile.document_type == "working paper"
