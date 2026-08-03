from __future__ import annotations

import json

import pytest

from sagebrief.config import Settings
from sagebrief.integrations import aiand
from sagebrief.integrations.aiand import KimiCompletion
from sagebrief.models import CitationRecord, MergedSectionAnalysis
from sagebrief.pdf import extract_pdf_pages
from sagebrief.synthesis import (
    MAX_RESOLVED_EVIDENCE_ITEMS,
    SynthesisError,
    build_allowed_citation_registry,
    deterministic_briefing_id,
    resolve_citations_from_registry,
    synthesize_briefing_with_kimi,
    synthesis_cache_key,
)
from sagebrief.validation import load_json, schema_path


def test_allowed_citation_registry_assigns_final_safe_ids(fixtures_dir):
    merged = _merged_from_fixture(fixtures_dir)

    registry = build_allowed_citation_registry(merged.citations)

    assert registry[0].id == "ev_001"
    assert registry[0].source_citation_id == "cit_0001"
    assert registry[0].quote == merged.citations[0].quote


def test_deterministic_briefing_id_matches_canonical_pattern():
    value = deterministic_briefing_id("doc-hash")

    assert value.startswith("brief_")
    assert len(value) == len("brief_") + 12
    assert value == value.lower()


def test_deterministic_briefing_id_is_stable_for_same_inputs():
    assert deterministic_briefing_id("doc-hash") == deterministic_briefing_id("doc-hash")


def test_deterministic_briefing_id_changes_with_document_hash():
    assert deterministic_briefing_id("doc-a") != deterministic_briefing_id("doc-b")


def test_synthesis_resolves_evidence_from_registry(fixtures_dir):
    payload = _provider_payload(fixtures_dir)
    registry = build_allowed_citation_registry(_merged_from_fixture(fixtures_dir).citations)

    resolved = resolve_citations_from_registry(payload, registry, document_hash="doc-hash")

    assert resolved["briefing_id"] == deterministic_briefing_id("doc-hash")
    assert resolved["evidence"][0]["id"] == "ev_001"
    assert resolved["evidence"][0]["quote"] == registry[0].quote
    assert resolved["evidence"][0]["section"] == "Validated source excerpt"


def test_synthesis_rejects_unknown_citation_id(fixtures_dir):
    payload = _provider_payload(fixtures_dir)
    payload["claims"][0]["citation_ids"] = ["ev_999"]
    registry = build_allowed_citation_registry(_merged_from_fixture(fixtures_dir).citations)

    with pytest.raises(SynthesisError, match="unknown citation IDs"):
        resolve_citations_from_registry(payload, registry, document_hash="doc-hash")


def test_synthesis_rejects_provider_written_quote_or_page(fixtures_dir):
    payload = _provider_payload(fixtures_dir)
    registry = build_allowed_citation_registry(_merged_from_fixture(fixtures_dir).citations)
    payload["evidence"][0]["quote"] = registry[0].quote
    payload["evidence"][0]["page"] = registry[0].page

    with pytest.raises(SynthesisError, match="provider-controlled evidence fields"):
        resolve_citations_from_registry(payload, registry, document_hash="doc-hash")


def test_synthesis_rejects_provider_written_briefing_id(fixtures_dir):
    payload = _provider_payload(fixtures_dir)
    payload["briefing_id"] = "brief_provider01"
    registry = build_allowed_citation_registry(_merged_from_fixture(fixtures_dir).citations)

    with pytest.raises(SynthesisError, match="provider-controlled root fields"):
        resolve_citations_from_registry(payload, registry, document_hash="doc-hash")


def test_repeated_citation_references_resolve_to_unique_evidence(fixtures_dir):
    payload = _provider_payload(fixtures_dir)
    _set_all_citation_groups(payload, ["ev_001", "ev_002", "ev_003"])
    payload["overview"]["citation_ids"] = ["ev_001", "ev_002", "ev_003"]
    payload["claims"][0]["citation_ids"] = ["ev_001", "ev_002"]
    payload["discussion_questions"][0]["citation_ids"] = ["ev_003"]
    registry = build_allowed_citation_registry(_merged_from_fixture(fixtures_dir).citations)

    resolved = resolve_citations_from_registry(payload, registry, document_hash="doc-hash")

    assert [item["id"] for item in resolved["evidence"]] == ["ev_001", "ev_002", "ev_003"]


def test_resolved_evidence_uses_first_reference_order(fixtures_dir):
    payload = _provider_payload(fixtures_dir)
    payload["overview"]["citation_ids"] = ["ev_003", "ev_001"]
    payload["mechanism"]["citation_ids"] = ["ev_002", "ev_003"]
    registry = build_allowed_citation_registry(_merged_from_fixture(fixtures_dir).citations)

    resolved = resolve_citations_from_registry(payload, registry, document_hash="doc-hash")

    assert [item["id"] for item in resolved["evidence"][:3]] == ["ev_003", "ev_001", "ev_002"]


def test_exactly_forty_unique_citations_pass(fixtures_dir):
    payload = _provider_payload(fixtures_dir)
    registry = _large_registry(fixtures_dir, MAX_RESOLVED_EVIDENCE_ITEMS)
    _assign_unique_citations(payload, MAX_RESOLVED_EVIDENCE_ITEMS)

    resolved = resolve_citations_from_registry(payload, registry, document_hash="doc-hash")

    assert len(resolved["evidence"]) == MAX_RESOLVED_EVIDENCE_ITEMS
    assert resolved["evidence"][-1]["id"] == "ev_040"


def test_forty_one_unique_citations_are_rejected_without_truncation(fixtures_dir):
    payload = _provider_payload(fixtures_dir)
    registry = _large_registry(fixtures_dir, MAX_RESOLVED_EVIDENCE_ITEMS + 1)
    _assign_unique_citations(payload, MAX_RESOLVED_EVIDENCE_ITEMS + 1)

    with pytest.raises(SynthesisError) as exc_info:
        resolve_citations_from_registry(payload, registry, document_hash="doc-hash")

    message = exc_info.value.sanitized_message
    assert "too_many_unique_citation_ids" in message
    assert "unique_citation_ids=41" in message
    assert "limit=40" in message
    assert "quote" not in message.lower()


def test_synthesize_briefing_with_kimi_validates_one_call(fixtures_dir):
    payload = _provider_payload(fixtures_dir)
    calls = []

    def completion(settings, *, messages, response_format):
        calls.append({"messages": messages, "response_format": response_format})
        return KimiCompletion(content=json.dumps(payload), finish_reason="stop")

    result = synthesize_briefing_with_kimi(
        document=extract_pdf_pages(fixtures_dir / "minimal.pdf"),
        merged=_merged_from_fixture(fixtures_dir),
        document_hash="doc-hash",
        settings=_settings(),
        schema_path=schema_path(),
        completion=completion,
    )

    assert result.briefing.document.filename == "minimal.pdf"
    assert result.repair_used is False
    assert len(calls) == 1
    assert calls[0]["response_format"] == {"type": "json_object"}
    prompt = calls[0]["messages"][1]["content"]
    assert "allowed_citation_registry" in prompt
    assert "document_wide_unique_citation_limit" in prompt
    assert "Do not include briefing_id" in prompt
    assert "strict_final_schema" not in prompt
    assert "provider_response_schema" in prompt
    assert str(MAX_RESOLVED_EVIDENCE_ITEMS) in prompt
    assert "page_text" not in prompt
    assert "cit_0001" not in prompt


def test_synthesize_briefing_rejects_invalid_without_repair(fixtures_dir):
    invalid = _provider_payload(fixtures_dir)
    invalid["claims"][0]["citation_ids"] = ["ev_999"]
    calls = 0

    def completion(settings, *, messages, response_format):
        nonlocal calls
        calls += 1
        return KimiCompletion(content=json.dumps(invalid), finish_reason="stop")

    with pytest.raises(SynthesisError, match="unknown citation IDs"):
        synthesize_briefing_with_kimi(
            document=extract_pdf_pages(fixtures_dir / "minimal.pdf"),
            merged=_merged_from_fixture(fixtures_dir),
            document_hash="doc-hash",
            settings=_settings(),
            schema_path=schema_path(),
            completion=completion,
        )

    assert calls == 1


def test_synthesis_rejects_uncited_required_content(fixtures_dir):
    payload = _provider_payload(fixtures_dir)
    payload["overview"]["citation_ids"] = []
    registry = build_allowed_citation_registry(_merged_from_fixture(fixtures_dir).citations)

    with pytest.raises(SynthesisError):
        resolve_citations_from_registry(payload, registry, document_hash="doc-hash")


def test_synthesis_rejects_schema_invalid_output_without_completion(fixtures_dir):
    payload = _provider_payload(fixtures_dir)
    payload.pop("overview")
    calls = 0

    def completion(settings, *, messages, response_format):
        nonlocal calls
        calls += 1
        return KimiCompletion(content=json.dumps(payload), finish_reason="stop")

    with pytest.raises(SynthesisError):
        synthesize_briefing_with_kimi(
            document=extract_pdf_pages(fixtures_dir / "minimal.pdf"),
            merged=_merged_from_fixture(fixtures_dir),
            document_hash="doc-hash",
            settings=_settings(),
            schema_path=schema_path(),
            completion=completion,
        )

    assert calls == 1


def test_synthesis_truncated_completion_is_sanitized(fixtures_dir):
    def completion(settings, *, messages, response_format):
        return KimiCompletion(content="{", finish_reason="length")

    with pytest.raises(SynthesisError) as exc_info:
        synthesize_briefing_with_kimi(
            document=extract_pdf_pages(fixtures_dir / "minimal.pdf"),
            merged=_merged_from_fixture(fixtures_dir),
            document_hash="doc-hash",
            settings=_settings(),
            schema_path=schema_path(),
            completion=completion,
        )

    assert exc_info.value.stage == "empty/truncated completion"


def test_synthesis_cache_key_uses_model_and_merged_hash(fixtures_dir):
    merged = _merged_from_fixture(fixtures_dir)

    first = synthesis_cache_key(document_hash="doc", merged=merged, model_id="model-a")
    second = synthesis_cache_key(document_hash="doc", merged=merged, model_id="model-b")

    assert first != second


def test_kimi_json_completion_uses_max_completion_tokens(monkeypatch):
    calls = []

    class FakeCompletions:
        def create(self, **kwargs):
            calls.append(kwargs)
            return type(
                "Response",
                (),
                {
                    "choices": [
                        type(
                            "Choice",
                            (),
                            {
                                "message": type("Message", (), {"content": "{}"})(),
                                "finish_reason": "stop",
                            },
                        )()
                    ]
                },
            )()

    fake_client = type("Client", (), {"chat": type("Chat", (), {"completions": FakeCompletions()})()})()
    monkeypatch.setattr(aiand, "aiand_client", lambda settings: fake_client)

    result = aiand.kimi_json_completion(
        _settings(),
        messages=[{"role": "user", "content": "Return JSON."}],
        response_format={"type": "json_object"},
    )

    assert result.content == "{}"
    assert calls[0]["max_completion_tokens"] == 32768
    assert "max_tokens" not in calls[0]


def _fixture_payload(fixtures_dir):
    payload = load_json(fixtures_dir / "valid_briefing.json")
    payload["validation"]["doubleword_status"] = "passed"
    return payload


def _provider_payload(fixtures_dir):
    payload = _fixture_payload(fixtures_dir)
    payload.pop("briefing_id", None)
    payload["evidence"] = [{"id": item["id"]} for item in payload["evidence"]]
    return payload


def _merged_from_fixture(fixtures_dir) -> MergedSectionAnalysis:
    payload = load_json(fixtures_dir / "valid_briefing.json")
    citations = [
        CitationRecord(
            id=f"cit_{index:04d}",
            chunk_id="chunk_001",
            page=item["page"],
            quote=item["quote"],
        )
        for index, item in enumerate(sorted(payload["evidence"], key=lambda value: value["id"]), start=1)
    ]
    return MergedSectionAnalysis(
        prompt_version="test-prompt",
        model="doubleword-test",
        document_hash="doc-hash",
        citations=citations,
    )


def _large_registry(fixtures_dir, count: int):
    extracted = extract_pdf_pages(fixtures_dir / "minimal.pdf")
    quote = "The issuer creates tokens when users deposit cash reserves."
    assert quote in extracted.pages[0].text
    citations = [
        CitationRecord(id=f"cit_{index:04d}", chunk_id="chunk_001", page=1, quote=quote)
        for index in range(1, count + 1)
    ]
    return build_allowed_citation_registry(citations)


def _assign_unique_citations(payload: dict, count: int) -> None:
    ids = [f"ev_{index:03d}" for index in range(1, count + 1)]
    _set_all_citation_groups(payload, ["ev_001", "ev_002", "ev_003"])
    groups = _citation_groups_for_assignment(payload)
    cursor = 0
    for group in groups:
        if cursor >= count:
            break
        group["citation_ids"] = ids[cursor : cursor + 5]
        cursor += len(group["citation_ids"])
    assert cursor >= count


def _set_all_citation_groups(payload: dict, citation_ids: list[str]) -> None:
    for group in _citation_groups_for_assignment(payload):
        group["citation_ids"] = list(citation_ids[:5])


def _citation_groups_for_assignment(payload: dict) -> list[dict]:
    groups = [payload["overview"], payload["mechanism"]]
    for field_name in (
        "actors",
        "claims",
        "assumptions",
        "risks",
        "metrics",
        "uncertainties",
        "glossary",
        "discussion_questions",
    ):
        groups.extend(payload[field_name])
    groups.extend(payload["mechanism"]["edges"])
    return groups


def _settings() -> Settings:
    return Settings(
        daytona_api_key=None,
        aiand_api_key="test-key",
        aiand_base_url="https://example.invalid/v1",
        aiand_model="moonshotai/kimi-k2.7-code",
        doubleword_api_key=None,
        doubleword_base_url=None,
        doubleword_model=None,
        nosana_api_key=None,
        nosana_base_url="https://example.invalid",
        request_timeout_seconds=90,
        max_parallel_extractions=4,
        aiand_synthesis_max_completion_tokens=32768,
    )
