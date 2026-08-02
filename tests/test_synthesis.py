from __future__ import annotations

import json

import pytest

from sagebrief.config import Settings
from sagebrief.integrations import aiand
from sagebrief.integrations.aiand import KimiCompletion
from sagebrief.models import CitationRecord, MergedSectionAnalysis
from sagebrief.pdf import extract_pdf_pages
from sagebrief.synthesis import (
    SynthesisError,
    build_allowed_citation_registry,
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


def test_synthesis_resolves_evidence_from_registry(fixtures_dir):
    payload = _fixture_payload(fixtures_dir)
    payload["evidence"][0]["section"] = "Model supplied section label"
    registry = build_allowed_citation_registry(_merged_from_fixture(fixtures_dir).citations)

    resolved = resolve_citations_from_registry(payload, registry)

    assert resolved["evidence"][0]["id"] == "ev_001"
    assert resolved["evidence"][0]["quote"] == registry[0].quote
    assert resolved["evidence"][0]["section"] == "Validated source excerpt"


def test_synthesis_rejects_unknown_citation_id(fixtures_dir):
    payload = _fixture_payload(fixtures_dir)
    payload["claims"][0]["citation_ids"] = ["ev_999"]
    registry = build_allowed_citation_registry(_merged_from_fixture(fixtures_dir).citations)

    with pytest.raises(SynthesisError, match="unknown citation IDs"):
        resolve_citations_from_registry(payload, registry)


def test_synthesis_rejects_modified_quote(fixtures_dir):
    payload = _fixture_payload(fixtures_dir)
    registry = build_allowed_citation_registry(_merged_from_fixture(fixtures_dir).citations)
    payload["evidence"][0]["quote"] = "This quote is different from the validated source."

    with pytest.raises(SynthesisError, match="modified quotation"):
        resolve_citations_from_registry(payload, registry)


def test_synthesize_briefing_with_kimi_validates_one_call(fixtures_dir):
    payload = _fixture_payload(fixtures_dir)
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
    assert "page_text" not in prompt
    assert "cit_0001" not in prompt


def test_synthesize_briefing_uses_one_repair_request(fixtures_dir):
    invalid = _fixture_payload(fixtures_dir)
    invalid["claims"][0]["citation_ids"] = ["ev_999"]
    valid = _fixture_payload(fixtures_dir)
    responses = [invalid, valid]

    def completion(settings, *, messages, response_format):
        return KimiCompletion(content=json.dumps(responses.pop(0)), finish_reason="stop")

    result = synthesize_briefing_with_kimi(
        document=extract_pdf_pages(fixtures_dir / "minimal.pdf"),
        merged=_merged_from_fixture(fixtures_dir),
        document_hash="doc-hash",
        settings=_settings(),
        schema_path=schema_path(),
        completion=completion,
    )

    assert result.repair_used is True
    assert not responses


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
