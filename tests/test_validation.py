from __future__ import annotations

import pytest

from sagebrief.pdf import extract_pdf_pages
from sagebrief.ui.render import SECTION_NAMES, briefing_sections
from sagebrief.validation import BriefingValidationError, load_json, validate_briefing_payload


def test_quote_verification_allows_normalized_whitespace(fixtures_dir):
    payload = load_json(fixtures_dir / "valid_briefing.json")
    payload["evidence"][0]["quote"] = "The issuer creates tokens when users deposit\ncash reserves."
    extracted = extract_pdf_pages(fixtures_dir / "minimal.pdf")

    briefing = validate_briefing_payload(
        payload,
        pages=extracted.pages,
        filename=extracted.filename,
        page_count=extracted.page_count,
    )

    assert briefing.validation.quotes_verified is True


def test_quote_verification_rejects_absent_quote(fixtures_dir):
    payload = load_json(fixtures_dir / "valid_briefing.json")
    payload["evidence"][0]["quote"] = "This quote is not present anywhere on the claimed page."
    extracted = extract_pdf_pages(fixtures_dir / "minimal.pdf")

    with pytest.raises(BriefingValidationError, match="ev_001"):
        validate_briefing_payload(
            payload,
            pages=extracted.pages,
            filename=extracted.filename,
            page_count=extracted.page_count,
        )


def test_missing_edge_node_and_self_loop_are_rejected(fixtures_dir):
    payload = load_json(fixtures_dir / "valid_briefing.json")
    payload["mechanism"]["edges"][0]["to_id"] = "node_99"
    payload["mechanism"]["edges"][1]["to_id"] = payload["mechanism"]["edges"][1]["from_id"]
    extracted = extract_pdf_pages(fixtures_dir / "minimal.pdf")

    with pytest.raises(BriefingValidationError, match="missing|self-loop"):
        validate_briefing_payload(
            payload,
            pages=extracted.pages,
            filename=extracted.filename,
            page_count=extracted.page_count,
        )


def test_invalid_fixture_is_rejected(fixtures_dir):
    payload = load_json(fixtures_dir / "invalid_briefing.json")
    extracted = extract_pdf_pages(fixtures_dir / "minimal.pdf")

    with pytest.raises(BriefingValidationError):
        validate_briefing_payload(
            payload,
            pages=extracted.pages,
            filename=extracted.filename,
            page_count=extracted.page_count,
        )


def test_schema_errors_do_not_echo_source_quotes(fixtures_dir):
    payload = load_json(fixtures_dir / "valid_briefing.json")
    sensitive_quote = payload["evidence"][0]["quote"]
    payload["evidence"] = [
        {
            **payload["evidence"][0],
            "id": f"ev_{index:03d}",
        }
        for index in range(1, 42)
    ]
    extracted = extract_pdf_pages(fixtures_dir / "minimal.pdf")

    with pytest.raises(BriefingValidationError) as exc_info:
        validate_briefing_payload(
            payload,
            pages=extracted.pages,
            filename=extracted.filename,
            page_count=extracted.page_count,
        )

    message = str(exc_info.value)
    assert "expected at most 40 items" in message
    assert sensitive_quote not in message


def test_valid_fixture_has_all_render_sections(fixtures_dir):
    payload = load_json(fixtures_dir / "valid_briefing.json")
    extracted = extract_pdf_pages(fixtures_dir / "minimal.pdf")
    briefing = validate_briefing_payload(
        payload,
        pages=extracted.pages,
        filename=extracted.filename,
        page_count=extracted.page_count,
    )

    sections = briefing_sections(briefing)

    assert tuple(sections) == SECTION_NAMES
    assert all(sections.values())
