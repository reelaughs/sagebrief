from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace

import httpx
import pytest

from sagebrief.config import Settings
from sagebrief.chunking import build_page_chunks
from sagebrief.evidence_registry import (
    MAX_REQUEST_EVIDENCE_PASSAGES,
    EvidencePassage,
    build_bounded_evidence_window,
    build_evidence_registry,
)
from sagebrief.integrations import doubleword
from sagebrief.integrations.doubleword import (
    ExtractionJobResult,
    StructuralDiagnostic,
    adapt_provider_section_payload,
    build_section_extract_messages,
    chunk_has_substantive_text,
    citation_validation_status,
    extract_section,
    is_suspicious_empty_extraction,
    map_sections_through_doubleword,
    parse_provider_json_object,
    response_schema_status,
    should_retry_suspicious_abstention,
    validate_request_chunk_context,
    with_user_retry_count,
)
from sagebrief.merge import merge_section_extracts
from sagebrief.models import PageText, SectionExtract, TextChunk
from sagebrief.pipeline import (
    AnalysisPipelineResult,
    analysis_cache_key,
    analysis_display_state,
    cached_analysis_result,
    extract_upload_to_pipeline,
    run_doubleword_analysis,
    run_core_analysis,
    store_analysis_state,
)
from sagebrief.semantic_chunking import (
    MAX_PROVIDER_EVIDENCE_PASSAGES,
    MAX_PROVIDER_REGISTRY_TOKENS,
    build_provider_semantic_chunks,
    provider_request_estimate,
)
from sagebrief.section_validation import (
    CitationGroundingDiagnostic,
    REASON_CITED_PAGE_OUTSIDE_CHUNK,
    REASON_ELLIPSIS,
    REASON_LINE_WRAP_HYPHENATION,
    REASON_NORMALIZED_MATCH,
    REASON_NOT_PRESENT,
    REASON_SUBSTANTIVE_MISMATCH,
    REASON_UNICODE_PUNCTUATION,
    SectionExtractValidationError,
    classify_quote_grounding,
    validate_section_extract,
)
from sagebrief.synthesis import SynthesisError, SynthesisResult, build_allowed_citation_registry
from sagebrief.validation import load_json, validate_briefing_payload


@pytest.mark.parametrize("case,path,code", [
    ("wrong_type", "$.actors[0].role", "string_type"),
    ("missing", "$.actors[0].role", "missing"),
    ("unknown", "$.actors[0].unexpected", "extra_forbidden"),
    ("enum", "$.extraction_disposition", "literal_error"),
    ("dangling", "$.claims[0].evidence_ids[0]", "unknown_id"),
    ("undersized", "$.claims[0].evidence_ids", "too_short"),
])
def test_schema_failure_persists_only_sanitized_diagnostics(monkeypatch, tmp_path, case, path, code):
    from sagebrief import schema_diagnostics

    target = tmp_path / "schema.jsonl"
    monkeypatch.setattr(schema_diagnostics, "SCHEMA_DIAGNOSTIC_PATH", target)
    payload = _provider_payload_from_canonical(_valid_payload())
    sensitive = "PRIVATE provider content never persist"
    if case == "wrong_type":
        payload["actors"][0]["role"] = {"text": sensitive}
    elif case == "missing":
        del payload["actors"][0]["role"]
    elif case == "unknown":
        payload["actors"][0]["unexpected"] = sensitive
    elif case == "enum":
        payload["extraction_disposition"] = sensitive
    elif case == "dangling":
        payload["claims"][0]["evidence_ids"] = [sensitive]
    else:
        payload["claims"][0]["evidence_ids"] = []
    client = FakeOpenAIClient([json.dumps(payload)])
    result = extract_section(client, "kimi-test", _chunk(), _pages(), json_mode=True,
                             max_attempts=1, provider_name="ai&")
    assert result.failure_category == "response_schema"
    assert len(client.calls) == 1
    saved = target.read_text(encoding="utf-8")
    record = json.loads(saved)
    assert record["provider"] == "ai&"
    assert record["model"] == "kimi-test"
    assert record["attempt_id"] == result.attempt_records[0].attempt_id
    assert any(issue["path"] == path and issue["error_type"] == code for issue in record["schema_errors"])
    assert record["missing_required_fields"] == (case == "missing")
    assert record["unknown_fields_present"] == (case == "unknown")
    assert record["array_cardinality_violation"] == (case == "undersized")
    assert record["evidence_resolution"]["unknown_id_count"] == (1 if case == "dangling" else 0)
    assert sensitive not in saved
    assert "The issuer creates tokens" not in saved
    assert "raw_data" not in record


@pytest.mark.parametrize("values,code", [([], "too_short"), (["private"] * 3, "too_long")])
def test_persistent_schema_array_constraints(monkeypatch, tmp_path, values, code):
    from pydantic import BaseModel, Field, ValidationError
    from sagebrief import schema_diagnostics

    class BoundedFixture(BaseModel):
        items: list[str] = Field(min_length=1, max_length=2)

    monkeypatch.setattr(schema_diagnostics, "SCHEMA_DIAGNOSTIC_PATH", tmp_path / "schema.jsonl")
    with pytest.raises(ValidationError) as caught:
        BoundedFixture.model_validate({"items": values})
    record = schema_diagnostics.persist_schema_diagnostic(
        attempt=SimpleNamespace(provider_name="ai&", model="test", attempt_id="test", chunk_id="chunk_001", pages=(1,)),
        finish_reason="stop", raw_data={"items": values}, normalized_keys=["items"],
        schema=BoundedFixture.model_json_schema(), registry=[], error=caught.value,
    )
    issue = record["schema_errors"][0]
    assert issue["error_type"] == code
    assert issue["expected"]["minItems"] == 1
    assert issue["expected"]["maxItems"] == 2
    assert issue["received"]["length"] == len(values)
    assert record["array_cardinality_violation"]
    assert "private" not in json.dumps(record)


def test_json_parse_failure_does_not_create_schema_log(monkeypatch, tmp_path):
    from sagebrief import schema_diagnostics

    target = tmp_path / "schema.jsonl"
    monkeypatch.setattr(schema_diagnostics, "SCHEMA_DIAGNOSTIC_PATH", target)
    result = extract_section(FakeOpenAIClient(['{"actors":']), "model", _chunk(), _pages(),
                             json_mode=True, max_attempts=1)
    assert result.failure_category == "json_parse"
    assert not target.exists()


def test_valid_section_extract_response_and_json_mode_request():
    client = FakeOpenAIClient([json.dumps(_provider_payload_from_canonical(_valid_payload()))])

    result = extract_section(client, "doubleword-model", _chunk(), _pages(), json_mode=True)

    assert result.passed
    assert result.extract is not None
    assert result.extract.chunk_id == "chunk_001"
    assert result.retry_count == 0
    assert client.calls[0]["response_format"] == {"type": "json_object"}
    assert client.calls[0]["model"] == "doubleword-model"


def test_successful_result_has_structural_diagnostic_statuses():
    client = FakeOpenAIClient([json.dumps(_provider_payload_from_canonical(_valid_payload()))])

    result = extract_section(client, "model", _chunk(), _pages(), json_mode=True)

    assert result.passed
    assert result.structural_diagnostic is not None
    assert result.structural_diagnostic.failure_stage == "none"
    assert response_schema_status(result) == "passed"
    assert citation_validation_status(result) == "passed"


def test_fenced_json_is_parsed_before_validation():
    payload = "```json\n" + json.dumps(_provider_payload_from_canonical(_valid_payload())) + "\n```"
    client = FakeOpenAIClient([payload])

    result = extract_section(client, "model", _chunk(), _pages(), json_mode=True)

    assert result.passed
    assert result.structural_diagnostic is not None
    assert result.structural_diagnostic.failure_stage == "none"


def test_parse_rejects_extra_content_after_json_object():
    with pytest.raises(json.JSONDecodeError):
        parse_provider_json_object(json.dumps(_valid_payload()) + "\ntrailing prose")


def test_missing_optional_arrays_are_filled_by_adapter():
    payload = {
        "chunk_id": "chunk_001",
        "pages": [1, 2],
        "document_profile": None,
    }

    adapted = adapt_provider_section_payload(payload)

    for field_name in (
        "actors",
        "resources",
        "actor_relationships",
        "claims",
        "mechanisms",
        "mechanism_relationships",
        "evidence",
        "assumptions",
        "risks",
        "metrics",
        "uncertainties",
        "glossary_terms",
    ):
        assert adapted[field_name] == []
    assert SectionExtract.model_validate(adapted)


def test_documented_aliases_are_normalized_before_canonical_validation():
    payload = _provider_payload_from_canonical(_valid_payload())
    payload["chunkId"] = payload.pop("chunk_id")
    payload["documentProfile"] = payload.pop("document_profile")
    payload["actorRelationships"] = payload.pop("actor_relationships")
    payload["mechanismRelationships"] = payload.pop("mechanism_relationships")
    payload["glossaryTerms"] = payload.pop("glossary_terms")
    payload["actors"][0]["actorType"] = payload["actors"][0].pop("actor_type")
    payload["claims"][0]["claimType"] = payload["claims"][0].pop("claim_type")
    payload["claims"][0]["evidenceIds"] = payload["claims"][0].pop("evidence_ids")
    payload["risks"][0]["tradeOff"] = payload["risks"][0].pop("trade_off")

    client = FakeOpenAIClient([json.dumps(payload)])
    result = extract_section(client, "model", _chunk(), _pages(), json_mode=True)

    assert result.passed
    assert result.extract is not None
    assert result.extract.actors[0].actor_type == "issuer"


def test_adapter_moves_resource_like_actor_to_resources_without_changing_quote():
    payload = _provider_payload_from_canonical(_valid_payload())
    payload["actors"].append(
        {
            "name": "Stablecoins",
            "actor_type": "resource",
            "role": "Reserve-backed token resource.",
            "evidence_ids": [_evidence_id_for_quote("This paper studies a reserve-backed stablecoin system.")],
        }
    )

    client = FakeOpenAIClient([json.dumps(payload)])
    result = extract_section(client, "model", _chunk(), _pages(), json_mode=True)

    assert result.passed
    assert result.extract is not None
    assert [actor.name for actor in result.extract.actors] == ["Issuer"]
    assert [resource.name for resource in result.extract.resources] == ["Stablecoins"]
    assert "stablecoin system" in result.extract.resources[0].quote


def test_build_section_extract_messages_include_required_context():
    messages = build_section_extract_messages(_chunk(), strict_json_only=False)
    text = "\n".join(message["content"] for message in messages)

    assert "Chunk ID: chunk_001" in text
    assert "Chunk pages: [1, 2]" in text
    assert "Evidence registry for this chunk" in text
    assert "evidence_chunk_001_0001" in text
    assert "Do not use outside knowledge" in text
    assert "Do not generate discussion questions" in text
    assert "Never generate quotation text" in text
    assert '"resources":[]' in text
    assert '"actor_relationships":[]' in text
    assert '"mechanism_relationships":[]' in text


@pytest.mark.parametrize("strict_json_only", [False, True])
@pytest.mark.parametrize("corrective_abstention_retry", [False, True])
def test_stage3_contract_explicit_profile_and_metric_types(strict_json_only, corrective_abstention_retry):
    messages = build_section_extract_messages(
        _chunk(), strict_json_only=strict_json_only,
        corrective_abstention_retry=corrective_abstention_retry,
    )
    text = "\n".join(message["content"] for message in messages)
    schema = doubleword.ProviderSectionExtract.model_json_schema()
    assert "broad_structure" not in text
    assert "broad_structure" not in json.dumps(schema)
    assert "broad_structure" not in doubleword.KEY_ALIASES
    assert "structure_summary is required" in text
    assert '"structure_summary":""' in text
    assert "structure_summary" in schema["$defs"]["ProviderDocumentProfile"]["required"]
    assert "Every metrics[*].value must be a JSON string or null" in text
    assert 'use "value":"100", never "value":100' in text
    assert '"value":null' in text
    metric_schema = schema["$defs"]["ProviderMetric"]["properties"]["value"]
    assert {item["type"] for item in metric_schema["anyOf"]} == {"string", "null"}


def test_observed_kimi_schema_failure_remains_rejected():
    from pydantic import ValidationError

    payload = _provider_payload_from_canonical(_valid_payload())
    payload["document_profile"]["broad_structure"] = payload["document_profile"].pop("structure_summary")
    payload["metrics"] = [{**payload["metrics"][0], "value": number} for number in (100, 200, 300)]
    with pytest.raises(ValidationError) as caught:
        adapt_provider_section_payload(payload, evidence_registry=build_evidence_registry(_chunk()), chunk=_chunk())
    failures = {(tuple(item["loc"]), item["type"]) for item in caught.value.errors()}
    assert failures == {
        (("document_profile", "structure_summary"), "missing"),
        (("document_profile", "broad_structure"), "extra_forbidden"),
    } | {(("metrics", index, "value"), "string_type") for index in range(3)}


@pytest.mark.parametrize("value", ["100", None])
def test_canonical_profile_and_metric_response_passes_without_schema_changes(value):
    payload = _provider_payload_from_canonical(_valid_payload())
    payload["metrics"][0]["value"] = value
    adapted = adapt_provider_section_payload(payload, evidence_registry=build_evidence_registry(_chunk()), chunk=_chunk())
    extract = SectionExtract.model_validate(adapted)
    validate_section_extract(extract, chunk=_chunk(), pages=_pages())
    assert extract.document_profile.structure_summary == payload["document_profile"]["structure_summary"]
    assert extract.metrics[0].value == value


def test_evidence_registry_has_stable_ids_and_document_order():
    first = build_evidence_registry(_chunk())
    second = build_evidence_registry(_chunk())

    assert [item.evidence_id for item in first] == [item.evidence_id for item in second]
    assert first[0].evidence_id == "evidence_chunk_001_0001"
    assert [(item.page, item.start_offset) for item in first] == sorted(
        (item.page, item.start_offset) for item in first
    )


def test_evidence_registry_sentence_segmentation():
    page = PageText(
        page=1,
        text="First supported sentence. Second supported sentence.",
        char_count=len("First supported sentence. Second supported sentence."),
    )
    chunk = build_page_chunks([page], target_chars=500, max_chars=500)[0]

    registry = build_evidence_registry(chunk)

    assert [item.text for item in registry] == [
        "First supported sentence.",
        "Second supported sentence.",
    ]


def test_bounded_evidence_window_preserves_ids_pages_and_document_order():
    page = PageText(
        page=1,
        text=" ".join(
            f"Stablecoin issuer reserve redemption sentence {index} describes users and tokens."
            for index in range(24)
        ),
        char_count=len(
            " ".join(
                f"Stablecoin issuer reserve redemption sentence {index} describes users and tokens."
                for index in range(24)
            )
        ),
    )
    chunk = build_page_chunks([page], target_chars=4000, max_chars=4000)[0]
    registry = build_evidence_registry(chunk)

    window = build_bounded_evidence_window(registry, max_passages=8, max_chars=2_000)

    assert len(window) == 8
    assert [item.evidence_id for item in window] == [item.evidence_id for item in registry[:8]]
    assert [item.page for item in window] == [1] * 8
    assert [item.start_offset for item in window] == sorted(item.start_offset for item in window)


def test_section_request_uses_bounded_evidence_window_without_renumbering_ids():
    page = PageText(
        page=1,
        text=" ".join(
            f"Stablecoin issuer reserve redemption sentence {index} describes users and tokens."
            for index in range(MAX_REQUEST_EVIDENCE_PASSAGES + 6)
        ),
        char_count=len(
            " ".join(
                f"Stablecoin issuer reserve redemption sentence {index} describes users and tokens."
                for index in range(MAX_REQUEST_EVIDENCE_PASSAGES + 6)
            )
        ),
    )
    chunk = build_page_chunks([page], target_chars=4000, max_chars=4000)[0]
    registry = build_evidence_registry(chunk)
    window = build_bounded_evidence_window(registry)
    provider_payload = {
        "chunk_id": chunk.id,
        "pages": chunk.pages,
        "extraction_disposition": "supported_content",
        "no_relevant_reason": None,
        "document_profile": None,
        "claims": [
            {
                "statement": "A stablecoin issuer and redemption process are described.",
                "claim_type": "descriptive",
                "evidence_ids": [window[0].evidence_id],
            }
        ],
    }
    client = FakeOpenAIClient([json.dumps(provider_payload)])

    extract_section(client, "model", chunk, [page], json_mode=True, max_attempts=1)

    request_text = "\n".join(message["content"] for message in client.calls[0]["messages"])
    assert len(window) == MAX_REQUEST_EVIDENCE_PASSAGES
    assert window[0].evidence_id in request_text
    assert window[-1].evidence_id in request_text
    assert registry[MAX_REQUEST_EVIDENCE_PASSAGES].evidence_id not in request_text


def test_provider_cannot_cite_evidence_outside_supplied_window():
    page = PageText(
        page=1,
        text=" ".join(
            f"Stablecoin issuer reserve redemption sentence {index} describes users and tokens."
            for index in range(24)
        ),
        char_count=len(
            " ".join(
                f"Stablecoin issuer reserve redemption sentence {index} describes users and tokens."
                for index in range(24)
            )
        ),
    )
    chunk = build_page_chunks([page], target_chars=4000, max_chars=4000)[0]
    registry = build_evidence_registry(chunk)
    window = build_bounded_evidence_window(registry, max_passages=8, max_chars=2_000)
    payload = {
        "chunk_id": chunk.id,
        "pages": chunk.pages,
        "extraction_disposition": "supported_content",
        "no_relevant_reason": None,
        "document_profile": None,
        "claims": [
            {
                "statement": "A stablecoin issuer and redemption process are described.",
                "claim_type": "descriptive",
                "evidence_ids": [registry[8].evidence_id],
            }
        ],
    }

    with pytest.raises(Exception, match="unknown evidence_id"):
        adapt_provider_section_payload(payload, evidence_registry=window, chunk=chunk)


def test_evidence_id_resolution_uses_exact_page_and_quotation():
    registry = build_evidence_registry(_chunk())
    target = registry[1]
    payload = {
        "chunk_id": "chunk_001",
        "pages": [1, 2],
        "extraction_disposition": "supported_content",
        "no_relevant_reason": None,
        "document_profile": None,
        "claims": [
            {
                "statement": "The issuer creates tokens when users deposit cash.",
                "claim_type": "mechanistic",
                "evidence_ids": [target.evidence_id],
            }
        ],
    }

    adapted = adapt_provider_section_payload(payload, evidence_registry=registry, chunk=_chunk())

    assert adapted["claims"][0]["page"] == target.page
    assert adapted["claims"][0]["quote"] == target.text


def test_evidence_id_from_another_chunk_is_rejected():
    registry = [
        *build_evidence_registry(_chunk()),
        EvidencePassage(
            evidence_id="evidence_chunk_999_0001",
            page=3,
            text="Another chunk passage.",
            start_offset=0,
            end_offset=len("Another chunk passage."),
        ),
    ]
    payload = {
        "chunk_id": "chunk_001",
        "pages": [1, 2],
        "extraction_disposition": "supported_content",
        "no_relevant_reason": None,
        "document_profile": None,
        "claims": [
            {
                "statement": "Another chunk passage is not active here.",
                "claim_type": "descriptive",
                "evidence_ids": ["evidence_chunk_999_0001"],
            }
        ],
    }

    with pytest.raises(Exception, match="outside active chunk"):
        adapt_provider_section_payload(payload, evidence_registry=registry, chunk=_chunk())


def test_unsupported_semantic_item_with_empty_evidence_is_rejected():
    payload = {
        "chunk_id": "chunk_001",
        "pages": [1, 2],
        "extraction_disposition": "supported_content",
        "no_relevant_reason": None,
        "document_profile": None,
        "claims": [
            {
                "statement": "Unsupported claim must not pass the provider contract.",
                "claim_type": "descriptive",
                "evidence_ids": [],
            }
        ],
    }

    with pytest.raises(Exception):
        adapt_provider_section_payload(payload, evidence_registry=build_evidence_registry(_chunk()), chunk=_chunk())


def test_multiple_valid_evidence_references_expand_to_canonical_items():
    registry = build_evidence_registry(_chunk())
    payload = {
        "chunk_id": "chunk_001",
        "pages": [1, 2],
        "extraction_disposition": "supported_content",
        "no_relevant_reason": None,
        "document_profile": None,
        "claims": [
            {
                "statement": "Issuer and custodian roles are both described.",
                "claim_type": "descriptive",
                "evidence_ids": [registry[1].evidence_id, registry[2].evidence_id],
            }
        ],
    }

    adapted = adapt_provider_section_payload(payload, evidence_registry=registry, chunk=_chunk())

    assert len(adapted["claims"]) == 2
    assert {item["quote"] for item in adapted["claims"]} == {registry[1].text, registry[2].text}


def test_provider_output_converts_to_strict_canonical_section_extract():
    adapted = adapt_provider_section_payload(
        _provider_payload_from_canonical(_valid_payload()),
        evidence_registry=build_evidence_registry(_chunk()),
        chunk=_chunk(),
    )

    extract = SectionExtract.model_validate(adapted)

    assert validate_section_extract(extract, chunk=_chunk(), pages=_pages()) is extract


def test_merge_deduplicates_multiple_resolved_citations_and_kimi_registry_builds():
    registry = build_evidence_registry(_chunk())
    payload = _provider_payload_from_canonical(_valid_payload())
    payload["claims"][0]["evidence_ids"] = [registry[1].evidence_id, registry[2].evidence_id]
    adapted = adapt_provider_section_payload(payload, evidence_registry=registry, chunk=_chunk())
    extract = SectionExtract.model_validate(adapted)

    merged = merge_section_extracts([extract], prompt_version="v1", model="m", document_hash="h")
    kimi_registry = build_allowed_citation_registry(merged.citations)

    assert len(merged.claims[0].citation_ids) == 2
    assert len(merged.citations) == len({citation.quote for citation in merged.citations})
    assert [item.id for item in kimi_registry][:2] == ["ev_001", "ev_002"]


def test_four_request_concurrency_limit(monkeypatch):
    active = 0
    max_active = 0
    lock = threading.Lock()

    def fake_extract_section(client, model, chunk, pages, *, json_mode):
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.05)
        with lock:
            active -= 1
        return ExtractionJobResult(
            chunk_id=chunk.id,
            extract=SectionExtract.model_validate(_valid_payload(chunk_id=chunk.id, pages=chunk.pages)),
            response_schema_validation_passed=True,
            citation_validation_passed=True,
        )

    monkeypatch.setattr(doubleword, "doubleword_client_from_env", lambda settings: object())
    monkeypatch.setattr(doubleword, "extract_section", fake_extract_section)

    chunks = [_chunk(f"chunk_{index:03d}") for index in range(1, 9)]
    results = map_sections_through_doubleword(chunks, _pages(), _settings(max_parallel=12), json_mode=True)

    assert len(results) == 8
    assert max_active <= 4


def test_malformed_json_retries_once():
    client = FakeOpenAIClient(["not json", json.dumps(_provider_payload_from_canonical(_valid_payload()))])

    result = extract_section(client, "model", _chunk(), _pages(), json_mode=True)

    assert result.passed
    assert result.retry_count == 1
    assert len(client.calls) == 2


def test_transport_connection_failure_does_not_retry_before_validation():
    client = FakeOpenAIClient([httpx.ConnectError("connect failed"), json.dumps(_provider_payload_from_canonical(_valid_payload()))])

    result = extract_section(client, "model", _chunk(), _pages(), json_mode=True, max_attempts=1)

    assert not result.passed
    assert result.failure_category == "transport"
    assert result.initial_call_count == 1
    assert result.automatic_retry_count == 0
    assert len(client.calls) == 1
    assert response_schema_status(result) == "not run"
    assert citation_validation_status(result) == "not run"


def test_doubleword_client_disables_sdk_retries_and_sets_timeout(monkeypatch):
    captured = {}

    class FakeOpenAIConstructor:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(doubleword, "OpenAI", FakeOpenAIConstructor)

    client = doubleword.doubleword_client_from_env(_settings())

    assert isinstance(client, FakeOpenAIConstructor)
    assert captured["max_retries"] == 0
    assert isinstance(captured["timeout"], httpx.Timeout)
    assert captured["timeout"].read == _settings().request_timeout_seconds
    assert captured["timeout"].connect <= _settings().request_timeout_seconds


def test_configured_deadline_reaches_transport(monkeypatch):
    captured = {}

    def fake_deadline_call(*, transport_config, kwargs, deadline_seconds):
        captured["transport_config"] = transport_config
        captured["deadline_seconds"] = deadline_seconds
        return doubleword.ChatCompletionPayload(
            content=json.dumps(_provider_payload_from_canonical(_valid_payload())),
            finish_reason="stop",
        )

    monkeypatch.setattr(doubleword, "_create_chat_completion_with_process_deadline", fake_deadline_call)

    result = extract_section(
        FakeOpenAIClient([]),
        "model",
        _chunk(),
        _pages(),
        json_mode=True,
        max_attempts=1,
        deadline_seconds=17,
        transport_config=doubleword.DoublewordTransportConfig("secret", "https://api.doubleword.ai/v1", 17),
    )

    assert result.passed
    assert captured["deadline_seconds"] == 17
    assert captured["transport_config"].timeout_seconds == 17


def test_process_deadline_terminates_underlying_operation(monkeypatch):
    process = FakeDeadlineSubprocess()

    monkeypatch.setattr(doubleword.subprocess, "Popen", lambda *_args, **_kwargs: process)

    with pytest.raises(doubleword.ProviderDeadlineExceeded):
        doubleword._create_chat_completion_with_process_deadline(
            transport_config=doubleword.DoublewordTransportConfig("secret", "https://api.doubleword.ai/v1", 90),
            kwargs={"model": "model", "messages": []},
            deadline_seconds=1,
        )

    assert process.killed


def test_deadline_failure_counts_initial_call_before_response(monkeypatch):
    def deadline_failure(**_kwargs):
        raise doubleword.ProviderDeadlineExceeded("provider_deadline_exceeded after 1 seconds")

    monkeypatch.setattr(doubleword, "_chat_completion_content", deadline_failure)

    result = extract_section(FakeOpenAIClient([]), "model", _chunk(), _pages(), json_mode=True, max_attempts=1)

    assert not result.passed
    assert result.failure_category == "provider_deadline_exceeded"
    assert result.initial_call_count == 1
    assert result.automatic_retry_count == 0
    assert result.corrective_abstention_retry_count == 0
    assert response_schema_status(result) == "not run"
    assert citation_validation_status(result) == "not run"
    assert len(result.attempt_records) == 1
    assert result.attempt_records[0].terminal_status == "deadline_exceeded"


def test_deadline_failure_does_not_trigger_corrective_abstention_retry(monkeypatch):
    def deadline_failure(**_kwargs):
        raise doubleword.ProviderDeadlineExceeded("provider_deadline_exceeded after 1 seconds")

    monkeypatch.setattr(doubleword, "_chat_completion_content", deadline_failure)

    result = extract_section(
        FakeOpenAIClient([]),
        "model",
        _chunk(),
        _pages(),
        json_mode=True,
        max_attempts=1,
        allow_abstention_retry=True,
    )

    assert result.failure_category == "provider_deadline_exceeded"
    assert result.initial_call_count == 1
    assert result.corrective_abstention_retry_count == 0
    assert len(result.attempt_records) == 1


def test_pydantic_validation_failure_retries_once():
    client = FakeOpenAIClient([json.dumps({"chunk_id": "chunk_001"}), json.dumps(_provider_payload_from_canonical(_valid_payload()))])

    result = extract_section(client, "model", _chunk(), _pages(), json_mode=True)

    assert result.passed
    assert result.retry_count == 1
    assert len(client.calls) == 2


def test_extra_fields_remain_schema_failures():
    payload = _provider_payload_from_canonical(_valid_payload())
    payload["unexpected"] = {"nested": "redacted"}
    client = FakeOpenAIClient([json.dumps(payload), json.dumps(payload)])

    result = extract_section(client, "model", _chunk(), _pages(), json_mode=True)

    assert not result.passed
    assert result.failure_category == "response_schema"
    assert result.structural_diagnostic is not None
    assert result.structural_diagnostic.failure_stage == "schema"
    assert any(issue.path == "unexpected" and issue.issue == "extra field" for issue in result.schema_validation_issues)


def test_failed_result_has_structural_diagnostic_statuses():
    payload = _provider_payload_from_canonical(_valid_payload())
    payload["unexpected"] = {"nested": "redacted"}
    client = FakeOpenAIClient([json.dumps(payload), json.dumps(payload)])

    result = extract_section(client, "model", _chunk(), _pages(), json_mode=True)

    assert not result.passed
    assert result.structural_diagnostic is not None
    assert result.structural_diagnostic.failure_stage == "schema"
    assert response_schema_status(result) == "failed"
    assert citation_validation_status(result) == "not run"


def test_wrong_nested_types_report_sanitized_paths_and_types():
    payload = _provider_payload_from_canonical(_valid_payload())
    payload["actors"][0]["evidence_ids"] = "not an array"
    payload["claims"] = {"statement": "not an array"}
    client = FakeOpenAIClient([json.dumps(payload), json.dumps(payload)])

    result = extract_section(client, "model", _chunk(), _pages(), json_mode=True)

    assert not result.passed
    assert result.failure_category == "response_schema"
    issue_map = {issue.path: issue for issue in result.schema_validation_issues}
    assert issue_map["actors.0.evidence_ids"].expected_type == "array"
    assert issue_map["actors.0.evidence_ids"].received_type == "string"
    assert issue_map["claims"].expected_type == "array"
    assert issue_map["claims"].received_type == "object"


def test_truncated_completion_is_detected_before_json_parse():
    client = FakeOpenAIClient([json.dumps(_provider_payload_from_canonical(_valid_payload()))[:80]], finish_reasons=["length"])

    result = extract_section(client, "model", _chunk(), _pages(), json_mode=True)

    assert not result.passed
    assert result.failure_category == "truncated_completion"
    assert result.structural_diagnostic is not None
    assert result.structural_diagnostic.failure_stage == "transport"
    assert result.structural_diagnostic.finish_reason == "length"
    assert len(client.calls) == 1
    assert response_schema_status(result) == "not run"
    assert citation_validation_status(result) == "not run"


def test_unknown_evidence_id_is_rejected_after_retry():
    payload = _provider_payload_from_canonical(_valid_payload())
    payload["actors"][0]["evidence_ids"] = ["evidence_chunk_001_9999"]
    client = FakeOpenAIClient([json.dumps(payload), json.dumps(payload)])

    result = extract_section(client, "model", _chunk(), _pages(), json_mode=True)

    assert not result.passed
    assert result.failure_category == "response_schema"
    assert "unknown evidence_id" in (result.error or "")
    assert result.response_schema_validation_passed is False
    assert result.citation_validation_passed is False


def test_provider_controlled_quote_and_page_fields_are_rejected():
    payload = _provider_payload_from_canonical(_valid_payload())
    payload["claims"][0]["page"] = 1
    payload["claims"][0]["quote"] = "Provider should not control this field."
    client = FakeOpenAIClient([json.dumps(payload), json.dumps(payload)])

    result = extract_section(client, "model", _chunk(), _pages(), json_mode=True)

    assert not result.passed
    assert result.failure_category == "response_schema"
    issue_paths = {issue.path for issue in result.schema_validation_issues}
    assert "claims.0.page" in issue_paths
    assert "claims.0.quote" in issue_paths


def test_whitespace_normalized_quotation_matching_passes():
    payload = _valid_payload()
    payload["claims"][0]["quote"] = "The issuer creates tokens when users deposit cash."
    page_one = _pages()[0].text.replace(
        "The issuer creates tokens when users deposit cash.",
        "The issuer creates tokens when users\ndeposit cash.",
    )
    pages = [PageText(page=1, text=page_one, char_count=len(page_one)), _pages()[1]]
    chunk = build_page_chunks(pages)[0]
    extract = SectionExtract.model_validate(payload)

    assert validate_section_extract(extract, chunk=chunk, pages=pages) is extract


def test_quote_grounding_exact_match():
    diagnostic = classify_quote_grounding(
        citation_id="claims[1]",
        cited_page=1,
        quote="Issuer creates tokens.",
        cited_page_text="Issuer creates tokens.",
        supplied_pages={1: "Issuer creates tokens."},
    )

    assert diagnostic.reason_code == ""
    assert diagnostic.exact_match_passed


def test_quote_grounding_whitespace_and_line_break_normalization():
    diagnostic = classify_quote_grounding(
        citation_id="claims[1]",
        cited_page=1,
        quote="Issuer creates tokens.",
        cited_page_text="Issuer\ncreates   tokens.",
        supplied_pages={1: "Issuer\ncreates   tokens."},
    )

    assert diagnostic.reason_code == REASON_NORMALIZED_MATCH
    assert diagnostic.unicode_whitespace_match_passed


def test_quote_grounding_non_breaking_spaces():
    diagnostic = classify_quote_grounding(
        citation_id="claims[1]",
        cited_page=1,
        quote="Issuer creates tokens.",
        cited_page_text="Issuer\u00a0creates tokens.",
        supplied_pages={1: "Issuer\u00a0creates tokens."},
    )

    assert diagnostic.reason_code == REASON_NORMALIZED_MATCH
    assert diagnostic.unicode_whitespace_match_passed


def test_quote_grounding_soft_hyphens():
    diagnostic = classify_quote_grounding(
        citation_id="claims[1]",
        cited_page=1,
        quote="Stablecoin issuer",
        cited_page_text="Stable\u00adcoin issuer",
        supplied_pages={1: "Stable\u00adcoin issuer"},
    )

    assert diagnostic.reason_code == REASON_NORMALIZED_MATCH
    assert diagnostic.unicode_whitespace_match_passed


def test_quote_grounding_safe_line_wrap_dehyphenation():
    diagnostic = classify_quote_grounding(
        citation_id="claims[1]",
        cited_page=1,
        quote="stablecoin issuer",
        cited_page_text="stable-\ncoin issuer",
        supplied_pages={1: "stable-\ncoin issuer"},
    )

    assert diagnostic.reason_code == REASON_LINE_WRAP_HYPHENATION
    assert diagnostic.line_wrap_hyphenation_match_passed


def test_quote_grounding_typographic_punctuation():
    diagnostic = classify_quote_grounding(
        citation_id="claims[1]",
        cited_page=1,
        quote='"reserve-backed"',
        cited_page_text="\u201creserve\u2011backed\u201d",
        supplied_pages={1: "\u201creserve\u2011backed\u201d"},
    )

    assert diagnostic.reason_code == REASON_UNICODE_PUNCTUATION
    assert diagnostic.typographic_punctuation_match_passed


def test_quote_grounding_rejects_ellipsis_even_if_words_overlap():
    diagnostic = classify_quote_grounding(
        citation_id="claims[1]",
        cited_page=1,
        quote="Issuer ... tokens.",
        cited_page_text="Issuer creates tokens.",
        supplied_pages={1: "Issuer creates tokens."},
    )

    assert diagnostic.reason_code == REASON_ELLIPSIS


def test_quote_grounding_rejects_paraphrase():
    diagnostic = classify_quote_grounding(
        citation_id="claims[1]",
        cited_page=1,
        quote="The issuer makes coins after money arrives.",
        cited_page_text="The issuer creates tokens when users deposit cash.",
        supplied_pages={1: "The issuer creates tokens when users deposit cash."},
    )

    assert diagnostic.reason_code in {REASON_SUBSTANTIVE_MISMATCH, REASON_NOT_PRESENT}
    assert not diagnostic.typographic_punctuation_match_passed


def test_wrong_page_citation_is_rejected_with_sanitized_reason():
    payload = _valid_payload()
    payload["claims"][0]["page"] = 2
    extract = SectionExtract.model_validate(payload)

    with pytest.raises(Exception) as exc_info:
        validate_section_extract(extract, chunk=_chunk(), pages=_pages())

    assert REASON_SUBSTANTIVE_MISMATCH in str(exc_info.value) or REASON_NOT_PRESENT in str(exc_info.value)


def test_cited_page_outside_chunk_reason_code():
    payload = _valid_payload()
    payload["claims"][0]["page"] = 3
    extract = SectionExtract.model_validate(payload)

    with pytest.raises(Exception) as exc_info:
        validate_section_extract(extract, chunk=_chunk(), pages=_pages())

    assert REASON_CITED_PAGE_OUTSIDE_CHUNK in str(exc_info.value)


def test_request_builder_and_validator_use_same_canonical_chunk_page_map():
    chunk = _chunk()
    validate_request_chunk_context(chunk)
    build_section_extract_messages(chunk, strict_json_only=False)

    extract = SectionExtract.model_validate(_valid_payload())

    assert validate_section_extract(extract, chunk=chunk, pages=_pages()) is extract


def test_title_only_chunk_may_validly_abstain():
    chunk = _title_only_chunk()
    client = FakeOpenAIClient([json.dumps(_empty_provider_payload(chunk, disposition="no_relevant_content"))])

    result = extract_section(client, "model", chunk, _title_only_pages(), json_mode=True, max_attempts=1)

    assert result.passed
    assert result.extract is not None
    assert result.failure_category is None
    assert result.structural_diagnostic is not None
    assert result.structural_diagnostic.provider_item_counts


def test_content_bearing_chunk_cannot_silently_pass_with_all_empty_output():
    chunk = _chunk()
    client = FakeOpenAIClient([json.dumps(_empty_provider_payload(chunk, disposition="no_relevant_content"))], usage=_fake_usage())

    result = extract_section(client, "model", chunk, _pages(), json_mode=True, max_attempts=1)

    assert not result.passed
    assert result.failure_category == "response_schema"
    assert result.response_schema_validation_passed is False
    assert result.citation_validation_passed is False
    assert should_retry_suspicious_abstention(result, chunk, build_evidence_registry(chunk))
    assert result.structural_diagnostic is not None
    assert result.structural_diagnostic.failure_stage == "schema"
    assert result.structural_diagnostic.finish_reason == "stop"
    assert result.structural_diagnostic.token_usage is not None
    assert result.structural_diagnostic.token_usage.total_tokens == 789
    assert all(item.count == 0 for item in result.structural_diagnostic.provider_item_counts)


def test_all_empty_arrays_with_supported_content_are_invalid():
    chunk = _chunk()
    client = FakeOpenAIClient([json.dumps(_empty_provider_payload(chunk, disposition="supported_content"))])

    result = extract_section(client, "model", chunk, _pages(), json_mode=True, max_attempts=1)

    assert not result.passed
    assert result.failure_category == "response_schema"
    assert result.response_schema_validation_passed is False
    assert result.citation_validation_passed is False
    assert result.schema_validation_issues
    assert result.schema_validation_issues[0].issue == "supported_content_with_no_semantic_items"


def test_mechanism_relation_short_label_is_valid():
    payload = _provider_payload_from_canonical(_valid_payload())
    payload["mechanisms"][0]["relation"] = "enables issuance"

    adapted = adapt_provider_section_payload(payload, evidence_registry=build_evidence_registry(_chunk()), chunk=_chunk())

    assert adapted["mechanisms"][0]["relation"] == "enables issuance"


def test_overlong_mechanism_relation_reports_length_without_content():
    payload = _provider_payload_from_canonical(_valid_payload())
    payload["mechanisms"][0]["relation"] = "x" * 81
    client = FakeOpenAIClient([json.dumps(payload)])

    result = extract_section(client, "model", _chunk(), _pages(), json_mode=True, max_attempts=1)

    assert not result.passed
    assert result.failure_category == "response_schema"
    issue = next(item for item in result.schema_validation_issues if item.path == "mechanisms.0.relation")
    assert issue.issue == "string too long"
    assert issue.expected_type == "string length within configured maximum"
    assert issue.received_type == "string length 81"
    assert "x" not in issue.received_type


def test_content_bearing_suspicious_abstention_triggers_one_corrective_retry():
    client = FakeOpenAIClient(
        [
            json.dumps(_empty_provider_payload(_chunk(), disposition="supported_content")),
            json.dumps(_provider_payload_from_canonical(_valid_payload())),
        ]
    )

    result = extract_section(
        client,
        "model",
        _chunk(),
        _pages(),
        json_mode=True,
        max_attempts=1,
        allow_abstention_retry=True,
    )

    assert result.passed
    assert len(client.calls) == 2
    assert result.initial_call_count == 1
    assert result.corrective_abstention_retry_count == 1
    assert result.automatic_retry_count == 0


def test_corrective_prompt_contains_required_abstention_instruction():
    client = FakeOpenAIClient(
        [
            json.dumps(_empty_provider_payload(_chunk(), disposition="supported_content")),
            json.dumps(_provider_payload_from_canonical(_valid_payload())),
        ]
    )

    extract_section(
        client,
        "model",
        _chunk(),
        _pages(),
        json_mode=True,
        max_attempts=1,
        allow_abstention_retry=True,
    )

    corrective_text = "\n".join(message["content"] for message in client.calls[1]["messages"])
    assert "Corrective abstention retry" in corrective_text
    assert "classified by the application as content-bearing" in corrective_text
    assert "prior attempt returned no supported semantic items" in corrective_text
    assert "Inspect the supplied evidence registry again" in corrective_text
    assert "using only supplied evidence_ids" in corrective_text
    assert "Omit unsupported individual items" in corrective_text


def test_repeated_abstention_stops_after_two_total_calls():
    client = FakeOpenAIClient(
        [
            json.dumps(_empty_provider_payload(_chunk(), disposition="supported_content")),
            json.dumps(_empty_provider_payload(_chunk(), disposition="supported_content")),
        ]
    )

    result = extract_section(
        client,
        "model",
        _chunk(),
        _pages(),
        json_mode=True,
        max_attempts=1,
        allow_abstention_retry=True,
    )

    assert not result.passed
    assert len(client.calls) == 2
    assert result.failure_category == "persistent_suspicious_empty_extraction"
    assert result.corrective_abstention_retry_count == 1


def test_title_only_no_relevant_abstention_does_not_corrective_retry():
    chunk = _title_only_chunk()
    client = FakeOpenAIClient([json.dumps(_empty_provider_payload(chunk, disposition="no_relevant_content"))])

    result = extract_section(
        client,
        "model",
        chunk,
        _title_only_pages(),
        json_mode=True,
        max_attempts=1,
        allow_abstention_retry=True,
    )

    assert result.passed
    assert len(client.calls) == 1
    assert result.corrective_abstention_retry_count == 0


def test_content_bearing_no_relevant_abstention_triggers_corrective_retry():
    client = FakeOpenAIClient(
        [
            json.dumps(_empty_provider_payload(_chunk(), disposition="no_relevant_content")),
            json.dumps(_provider_payload_from_canonical(_valid_payload())),
        ]
    )

    result = extract_section(
        client,
        "model",
        _chunk(),
        _pages(),
        json_mode=True,
        max_attempts=1,
        allow_abstention_retry=True,
    )

    assert result.passed
    assert len(client.calls) == 2
    assert result.corrective_abstention_retry_count == 1


def test_unknown_evidence_id_is_not_corrective_retried():
    payload = _provider_payload_from_canonical(_valid_payload())
    payload["claims"][0]["evidence_ids"] = ["evidence_chunk_001_9999"]
    client = FakeOpenAIClient([json.dumps(payload)])

    result = extract_section(
        client,
        "model",
        _chunk(),
        _pages(),
        json_mode=True,
        max_attempts=1,
        allow_abstention_retry=True,
    )

    assert not result.passed
    assert len(client.calls) == 1
    assert result.corrective_abstention_retry_count == 0


def test_citation_failure_is_not_corrective_retried(monkeypatch):
    def validation_failure(*_args, **_kwargs):
        raise SectionExtractValidationError(
            [
                CitationGroundingDiagnostic(
                    citation_id="claims[0]",
                    cited_page=1,
                    quotation_length=10,
                    reason_code=REASON_NOT_PRESENT,
                    exact_match_passed=False,
                    unicode_whitespace_match_passed=False,
                    line_wrap_hyphenation_match_passed=False,
                    typographic_punctuation_match_passed=False,
                )
            ]
        )

    monkeypatch.setattr(doubleword, "validate_section_extract", validation_failure)
    client = FakeOpenAIClient([json.dumps(_provider_payload_from_canonical(_valid_payload()))])

    result = extract_section(
        client,
        "model",
        _chunk(),
        _pages(),
        json_mode=True,
        max_attempts=1,
        allow_abstention_retry=True,
    )

    assert not result.passed
    assert result.failure_category == "citation_validation"
    assert len(client.calls) == 1
    assert result.corrective_abstention_retry_count == 0


def test_ordinary_schema_failure_is_not_corrective_retried():
    payload = _provider_payload_from_canonical(_valid_payload())
    payload["mechanisms"][0]["relation"] = "x" * 81
    client = FakeOpenAIClient([json.dumps(payload)])

    result = extract_section(
        client,
        "model",
        _chunk(),
        _pages(),
        json_mode=True,
        max_attempts=1,
        allow_abstention_retry=True,
    )

    assert not result.passed
    assert len(client.calls) == 1
    assert result.corrective_abstention_retry_count == 0


def test_mixed_title_plus_substantive_pages_is_content_bearing():
    chunk = _mixed_title_substantive_chunk()
    registry = build_evidence_registry(chunk)
    extract = SectionExtract.model_validate(_empty_canonical_payload(chunk))

    assert chunk_has_substantive_text(chunk, registry)
    assert is_suspicious_empty_extraction(chunk, registry, extract)


def test_title_page_metadata_does_not_suppress_later_pages():
    pages = [
        PageText(page=1, text="Stablecoin briefing\nTitle page", char_count=len("Stablecoin briefing\nTitle page")),
        PageText(page=2, text=_pages()[0].text, char_count=len(_pages()[0].text)),
        PageText(page=3, text=_pages()[1].text, char_count=len(_pages()[1].text)),
    ]

    chunks = build_provider_semantic_chunks(pages)

    assert [page.page for page in pages] == [1, 2, 3]
    assert chunks[0].pages == [2, 3]
    assert "[[page 1]]" not in chunks[0].text
    assert "[[page 2]]" in chunks[0].text


def test_successful_page_four_chunk_identity_remains_third_semantic_unit():
    title = "Stablecoin briefing\nTitle page"
    page_two = _pages()[0].text * 10
    page_three = _pages()[1].text * 10
    page_four = "Definitions and closing discussion. " * 260
    pages = [
        PageText(page=1, text=title, char_count=len(title)),
        PageText(page=2, text=page_two, char_count=len(page_two)),
        PageText(page=3, text=page_three, char_count=len(page_three)),
        PageText(page=4, text=page_four, char_count=len(page_four)),
    ]

    chunks = build_provider_semantic_chunks(pages)

    assert chunks[0].id == "chunk_001"
    assert chunks[0].pages == [2]
    assert chunks[1].id == "chunk_002"
    assert chunks[1].pages == [3]
    assert chunks[2].id == "chunk_003"
    assert chunks[2].pages == [4]


def test_short_pdf_capacity_plan_splits_pages_two_three_and_four():
    from sagebrief.pipeline import extract_path_to_pipeline

    result = extract_path_to_pipeline("demo_docs/WPRC SG -2026-JUL-14- - Stablecoins (1).pdf")

    assert [page.page for page in result.document.pages] == [1, 2, 3, 4]
    assert [chunk.pages for chunk in result.chunks] == [[2], [3], [4]]
    estimates = [provider_request_estimate(chunk) for chunk in result.chunks]
    assert all(estimate.registry_token_estimate <= MAX_PROVIDER_REGISTRY_TOKENS for estimate in estimates)
    assert all(estimate.evidence_passage_count <= MAX_PROVIDER_EVIDENCE_PASSAGES for estimate in estimates)


def test_combined_pages_two_three_exceed_capacity_but_individual_pages_fit():
    from sagebrief.chunking import build_page_chunks

    pages = _capacity_pages()
    page_two = build_page_chunks([pages[1]])[0]
    page_three = build_page_chunks([pages[2]])[0]
    combined = build_page_chunks([pages[1], pages[2]])[0]

    assert provider_request_estimate(page_two).within_budget
    assert provider_request_estimate(page_three).within_budget
    assert not provider_request_estimate(combined).within_budget


def test_single_oversized_page_is_deterministically_subdivided():
    text = " ".join(f"Sentence {index} describes stablecoin reserves and redemption mechanics." for index in range(140))
    page = PageText(page=2, text=text, char_count=len(text))

    first = build_provider_semantic_chunks([page])
    second = build_provider_semantic_chunks([page])

    assert len(first) > 1
    assert [chunk.id for chunk in first] == [chunk.id for chunk in second]
    assert all(chunk.pages == [2] for chunk in first)
    assert all(provider_request_estimate(chunk).within_budget for chunk in first)


def test_page_coverage_includes_metadata_only_pages(fixtures_dir):
    from sagebrief.pipeline import extract_upload_to_pipeline

    result = extract_upload_to_pipeline((fixtures_dir / "minimal.pdf").read_bytes(), filename="minimal.pdf")

    assert [page.page for page in result.document.pages] == list(range(1, result.document.page_count + 1))
    assert result.chunks


def test_suspicious_empty_output_blocks_generate_briefing():
    chunks = [_chunk("chunk_001"), _chunk("chunk_002")]

    def mapper(chunks, pages, settings, **kwargs):
        return [
            ExtractionJobResult(
                chunk_id="chunk_001",
                extract=SectionExtract.model_validate(_empty_canonical_payload(chunks[0])),
                error="suspicious empty extraction",
                response_schema_validation_passed=True,
                citation_validation_passed=True,
                failure_category="suspicious_empty_extraction",
            ),
            ExtractionJobResult(
                chunk_id="chunk_002",
                extract=SectionExtract.model_validate(_valid_payload(chunk_id="chunk_002")),
                response_schema_validation_passed=True,
                citation_validation_passed=True,
            ),
        ]

    result = run_doubleword_analysis(
        document=_document(),
        chunks=chunks,
        document_hash="hash-a",
        settings=_settings(),
        mapper=mapper,
    )
    session_state = {}
    store_analysis_state(session_state, result)

    assert result.analysis_status == "suspicious_empty_extraction"
    assert session_state["analysis_status"] == "suspicious_empty_extraction"
    assert result.processed_chunk_count == 1
    assert not result.ready_for_synthesis


def test_partial_chunk_failure_is_preserved_in_merge():
    chunks = [_chunk("chunk_001"), _chunk("chunk_002")]

    def mapper(chunks, pages, settings, **kwargs):
        return [
            ExtractionJobResult(
                chunk_id="chunk_001",
                extract=SectionExtract.model_validate(_valid_payload(chunk_id="chunk_001")),
                response_schema_validation_passed=True,
                citation_validation_passed=True,
            ),
            ExtractionJobResult(
                chunk_id="chunk_002",
                extract=None,
                error="provider timeout",
                failure_category="provider_error",
            ),
        ]

    result = run_doubleword_analysis(
        document=_document(),
        chunks=chunks,
        document_hash="hash-a",
        settings=_settings(),
        mapper=mapper,
    )

    assert result.processed_chunk_count == 1
    assert result.failed_chunk_ids == ["chunk_002"]
    assert result.merged.failed_chunks == ["chunk_002"]
    assert result.analysis_status == "partial_failure"
    assert not result.ready_for_synthesis


def test_retry_failed_chunks_only():
    chunks = [_chunk("chunk_001"), _chunk("chunk_002")]
    existing = [
        ExtractionJobResult(
            chunk_id="chunk_001",
            extract=SectionExtract.model_validate(_valid_payload(chunk_id="chunk_001")),
            response_schema_validation_passed=True,
            citation_validation_passed=True,
        ),
        ExtractionJobResult(
            chunk_id="chunk_002",
            extract=None,
            error="first failure",
            failure_category="response_schema",
        ),
    ]
    seen_retry_ids = []

    def mapper(chunks, pages, settings, **kwargs):
        seen_retry_ids.extend(sorted(kwargs["retry_chunk_ids"]))
        return [
            ExtractionJobResult(
                chunk_id="chunk_002",
                extract=SectionExtract.model_validate(_valid_payload(chunk_id="chunk_002")),
                response_schema_validation_passed=True,
                citation_validation_passed=True,
                automatic_retry_count=1,
            )
        ]

    result = run_doubleword_analysis(
        document=_document(),
        chunks=chunks,
        document_hash="hash-a",
        settings=_settings(),
        existing_results=existing,
        retry_chunk_ids={"chunk_002"},
        mapper=mapper,
    )

    assert seen_retry_ids == ["chunk_002"]
    assert result.processed_chunk_count == 2
    assert result.failed_chunk_ids == []
    assert result.ready_for_synthesis
    assert result.map_results[0].chunk_id == "chunk_001"
    assert result.map_results[0].extract == existing[0].extract
    assert result.map_results[1].user_retry_count == 1


def test_deterministic_merge_deduplicates_and_preserves_multiple_citations():
    first = SectionExtract.model_validate(_valid_payload(chunk_id="chunk_001"))
    second_payload = _valid_payload(chunk_id="chunk_002")
    second_payload["actors"][0]["name"] = "issuer"
    second_payload["actors"][0]["quote"] = "A stablecoin issuer is the entity that creates tokens."
    second = SectionExtract.model_validate(second_payload)

    merged_a = merge_section_extracts([second, first], prompt_version="v1", model="m", document_hash="h")
    merged_b = merge_section_extracts([first, second], prompt_version="v1", model="m", document_hash="h")

    assert merged_a.model_dump() == merged_b.model_dump()
    assert len(merged_a.actors) == 1
    assert merged_a.actors[0].id == "actor_001"
    assert merged_a.actors[0].chunk_ids == ["chunk_001", "chunk_002"]
    assert len(merged_a.actors[0].citation_ids) == 2


def test_stable_ids_and_ordering():
    payload = _valid_payload()
    payload["actors"].append(
        {
            "name": "Custodian",
            "actor_type": "custodian",
            "role": "Holds reserve assets.",
            "page": 1,
            "quote": "Custodians hold reserve assets.",
        }
    )
    extract = SectionExtract.model_validate(payload)

    merged = merge_section_extracts([extract], prompt_version="v1", model="m", document_hash="h")

    assert [actor.id for actor in merged.actors] == ["actor_001", "actor_002"]
    assert [actor.title for actor in merged.actors] == ["Custodian", "Issuer"]


def test_session_cache_prevents_duplicate_provider_call_path():
    calls = 0

    def mapper(chunks, pages, settings, **kwargs):
        nonlocal calls
        calls += 1
        return [
            ExtractionJobResult(
                chunk_id="chunk_001",
                extract=SectionExtract.model_validate(_valid_payload()),
                response_schema_validation_passed=True,
                citation_validation_passed=True,
            )
        ]

    settings = _settings(model="model-a")
    session_state = {}
    result = run_doubleword_analysis(
        document=_document(),
        chunks=[_chunk()],
        document_hash="hash-a",
        settings=settings,
        mapper=mapper,
    )
    store_analysis_state(session_state, result)

    cached = cached_analysis_result(session_state, cache_key=result.cache_key)

    assert cached is not None
    assert calls == 1


def test_cache_invalidation_when_document_model_or_prompt_changes():
    base = analysis_cache_key("doc-a", "model-a", "prompt-v1")

    assert analysis_cache_key("doc-b", "model-a", "prompt-v1") != base
    assert analysis_cache_key("doc-a", "model-b", "prompt-v1") != base
    assert analysis_cache_key("doc-a", "model-a", "prompt-v2") != base


def test_schema_failure_is_not_mislabeled_as_citation_failure():
    payload = _provider_payload_from_canonical(_valid_payload())
    payload["actors"][0].pop("role")
    payload["actors"][0]["evidence_ids"] = "one"
    payload["actors"][0]["unexpected"] = "redacted by sanitizer"
    client = FakeOpenAIClient([json.dumps(payload), json.dumps(payload)])

    result = extract_section(client, "model", _chunk(), _pages(), json_mode=True)

    assert not result.passed
    assert result.failure_category == "response_schema"
    assert result.response_schema_validation_passed is False
    assert result.citation_validation_passed is False
    assert result.schema_validation_issues
    issue_paths = {issue.path for issue in result.schema_validation_issues}
    assert "actors.0.role" in issue_paths
    assert "actors.0.unexpected" in issue_paths
    assert all("redacted" not in issue.path for issue in result.schema_validation_issues)
    assert any(issue.expected_type == "array" and issue.received_type == "string" for issue in result.schema_validation_issues)


def test_legacy_missing_optional_diagnostic_renders_without_attribute_error(monkeypatch):
    import app

    fake_st = FakeStreamlit()
    legacy_result = SimpleNamespace(
        chunk_id="chunk_001",
        extract=None,
        error="legacy failure",
        automatic_retry_count=0,
        user_retry_count=0,
        response_schema_validation_passed=False,
        citation_validation_passed=False,
        failure_category="response_schema",
        schema_validation_issues=(),
        passed=False,
    )
    fake_st.session_state = {
        "section_map_results": [legacy_result],
        "document_chunks": [_chunk()],
    }
    monkeypatch.setattr(app, "st", fake_st)

    app._render_section_review()

    assert any("chunk_001" in item for item in fake_st.markdowns)
    assert any("response schema: failed" in item for item in fake_st.captions)


def test_stale_analysis_state_is_cleared_without_uploaded_extraction(monkeypatch):
    import app

    fake_st = FakeStreamlit()
    document = _document()
    chunks = [_chunk("chunk_001")]
    fake_st.session_state = {
        "extracted_document": document,
        "document_chunks": chunks,
        "document_hash": "hash-a",
        "extraction_status": "ready_for_analysis",
        "uploaded_file_key": "short.pdf:123",
        "analysis_cache_key": "old-cache",
        "section_map_results": [
            SimpleNamespace(
                chunk_id="chunk_001",
                extract=None,
                error="APIConnectionError: Connection error.",
                failure_category="transport",
                passed=False,
            )
        ],
        "merged_analysis": object(),
        "analysis_status": "partial_failure",
        "required_chunk_count": 1,
    }
    monkeypatch.setattr(app, "st", fake_st)

    app._ensure_session_defaults()

    assert fake_st.session_state["extracted_document"] is document
    assert fake_st.session_state["document_chunks"] == chunks
    assert fake_st.session_state["extraction_status"] == "ready_for_analysis"
    assert fake_st.session_state["section_map_results"] == []
    assert fake_st.session_state["merged_analysis"] is None
    assert fake_st.session_state["analysis_status"] is None
    assert fake_st.session_state["analysis_state_version"] == app.ANALYSIS_STATE_VERSION


def test_internal_errors_are_not_mislabeled_as_provider_failures(monkeypatch):
    def broken_extract(*_args, **_kwargs):
        raise AttributeError("structural_diagnostic")

    monkeypatch.setattr(doubleword, "doubleword_client_from_env", lambda settings: object())
    monkeypatch.setattr(doubleword, "extract_section", broken_extract)

    result = map_sections_through_doubleword([_chunk()], _pages(), _settings(), json_mode=True)[0]

    assert not result.passed
    assert result.failure_category == "internal_application_error"
    assert result.structural_diagnostic is not None
    assert result.structural_diagnostic.failure_stage == "internal_application_error"
    assert response_schema_status(result) == "not run"
    assert citation_validation_status(result) == "not run"


def test_internal_error_result_statuses_are_not_run():
    result = ExtractionJobResult(
        chunk_id="chunk_001",
        extract=None,
        error="internal application error",
        failure_category="internal_application_error",
        structural_diagnostic=StructuralDiagnostic(failure_stage="internal_application_error"),
    )

    assert response_schema_status(result) == "not run"
    assert citation_validation_status(result) == "not run"


def test_json_mode_is_sent_on_automatic_schema_retry():
    client = FakeOpenAIClient([json.dumps({"chunk_id": "chunk_001"}), json.dumps(_provider_payload_from_canonical(_valid_payload()))])

    result = extract_section(client, "model", _chunk(), _pages(), json_mode=True)

    assert result.passed
    assert [call["response_format"] for call in client.calls] == [
        {"type": "json_object"},
        {"type": "json_object"},
    ]


def test_retries_disabled_makes_one_request_for_schema_failure():
    client = FakeOpenAIClient([json.dumps({"chunk_id": "chunk_001"})])

    result = extract_section(client, "model", _chunk(), _pages(), json_mode=True, max_attempts=1)

    assert not result.passed
    assert result.failure_category == "response_schema"
    assert len(client.calls) == 1
    assert result.automatic_retry_count == 0


def test_pipeline_passes_retries_zero_as_one_attempt_per_chunk():
    seen_max_attempts = []

    def mapper(chunks, pages, settings, **kwargs):
        seen_max_attempts.append(kwargs["max_attempts"])
        return [
            ExtractionJobResult(
                chunk_id=chunk.id,
                extract=None,
                error="response schema validation failed",
                failure_category="response_schema",
            )
            for chunk in chunks
        ]

    chunks = [_chunk("chunk_001"), _chunk("chunk_002")]
    result = run_doubleword_analysis(
        document=_document(),
        chunks=chunks,
        document_hash="hash-a",
        settings=_settings(),
        max_attempts=1,
        mapper=mapper,
    )

    assert seen_max_attempts == [1]
    assert result.processed_chunk_count == 0
    assert result.required_chunk_count == 2


def test_pipeline_stop_on_first_failure_submits_only_first_failed_chunk():
    seen_chunks = []

    def mapper(chunks, pages, settings, **kwargs):
        assert kwargs["stop_on_first_failure"] is True
        for chunk in chunks:
            seen_chunks.append(chunk.id)
            return [
                ExtractionJobResult(
                    chunk_id=chunk.id,
                    extract=None,
                    error="response schema validation failed",
                    failure_category="response_schema",
                )
            ]
        return []

    result = run_doubleword_analysis(
        document=_document(),
        chunks=[_chunk("chunk_001"), _chunk("chunk_002"), _chunk("chunk_003")],
        document_hash="hash-a",
        settings=_settings(),
        max_attempts=1,
        stop_on_first_failure=True,
        mapper=mapper,
    )

    assert seen_chunks == ["chunk_001"]
    assert [item.chunk_id for item in result.map_results] == ["chunk_001"]
    assert not result.ready_for_synthesis


def test_stop_on_first_terminal_failure_after_corrective_retry(monkeypatch):
    first_payload = _empty_provider_payload(_chunk("chunk_001"), disposition="supported_content")
    second_payload = _empty_provider_payload(_chunk("chunk_001"), disposition="supported_content")
    client = FakeOpenAIClient([json.dumps(first_payload), json.dumps(second_payload)])
    monkeypatch.setattr(doubleword, "doubleword_client_from_env", lambda settings: client)

    result = map_sections_through_doubleword(
        [_chunk("chunk_001"), _chunk("chunk_002")],
        _pages(),
        _settings(),
        json_mode=True,
        max_attempts=1,
        stop_on_first_failure=True,
        allow_abstention_retry=True,
    )

    assert len(client.calls) == 2
    assert [item.chunk_id for item in result] == ["chunk_001"]
    assert result[0].failure_category == "persistent_suspicious_empty_extraction"
    assert result[0].corrective_abstention_retry_count == 1


def test_progress_labels_distinguish_starting_waiting_and_passed(monkeypatch):
    client = FakeOpenAIClient([json.dumps(_provider_payload_from_canonical(_valid_payload()))])
    monkeypatch.setattr(doubleword, "doubleword_client_from_env", lambda settings: client)
    events = []

    result = map_sections_through_doubleword(
        [_chunk("chunk_001")],
        _pages(),
        _settings(),
        json_mode=True,
        max_attempts=1,
        stop_on_first_failure=True,
        allow_abstention_retry=True,
        progress_callback=lambda index, total, chunk_id, state: events.append((index, total, chunk_id, state)),
    )

    assert result[0].passed
    assert events == [
        (1, 1, "chunk_001", "starting"),
        (1, 1, "chunk_001", "waiting"),
        (1, 1, "chunk_001", "passed"),
    ]


def test_successful_existing_chunk_is_not_called_again_on_retry():
    existing = [
        ExtractionJobResult(
            chunk_id="chunk_001",
            extract=SectionExtract.model_validate(_valid_payload(chunk_id="chunk_001")),
            response_schema_validation_passed=True,
            citation_validation_passed=True,
        ),
        ExtractionJobResult(
            chunk_id="chunk_002",
            extract=None,
            error="suspicious empty extraction",
            failure_category="suspicious_empty_extraction",
        ),
    ]
    seen_chunks = []

    def mapper(chunks, pages, settings, **kwargs):
        seen_chunks.extend(chunk.id for chunk in chunks if chunk.id in kwargs["retry_chunk_ids"])
        return [
            ExtractionJobResult(
                chunk_id="chunk_002",
                extract=SectionExtract.model_validate(_valid_payload(chunk_id="chunk_002")),
                response_schema_validation_passed=True,
                citation_validation_passed=True,
                corrective_abstention_retry_count=1,
            )
        ]

    result = run_doubleword_analysis(
        document=_document(),
        chunks=[_chunk("chunk_001"), _chunk("chunk_002")],
        document_hash="hash-a",
        settings=_settings(),
        existing_results=existing,
        retry_chunk_ids={"chunk_002"},
        mapper=mapper,
    )

    assert seen_chunks == ["chunk_002"]
    assert result.map_results[0].extract == existing[0].extract
    assert result.ready_for_synthesis


def test_app_controlled_verification_uses_zero_automatic_retries(monkeypatch):
    import app

    fake_st = FakeStreamlit()
    monkeypatch.setattr(app, "st", fake_st)
    captured = {}

    extract = SectionExtract.model_validate(_valid_payload(chunk_id="chunk_001"))
    merged = merge_section_extracts([extract], prompt_version="v1", model="m", document_hash="h")
    analysis_result = AnalysisPipelineResult(
        cache_key="analysis-cache",
        map_results=[
            ExtractionJobResult(
                chunk_id="chunk_001",
                extract=extract,
                response_schema_validation_passed=True,
                citation_validation_passed=True,
            )
        ],
        merged=merged,
        required_chunk_count=1,
    )

    def fake_run_core_analysis(**kwargs):
        captured.update(kwargs)
        return analysis_result

    monkeypatch.setattr(app, "run_core_analysis", fake_run_core_analysis)
    fake_st.session_state = {"document_hash": "h", "section_map_results": []}

    app._run_analysis(_document(), [_chunk()], _settings())

    assert captured["max_attempts"] == 1
    assert captured["stop_on_first_failure"] is True
    assert captured["allow_abstention_retry"] is True
    assert app.APP_SECTION_EXTRACTION_AUTOMATIC_RETRIES == 0


def test_core_analysis_defaults_to_aiand_model_with_optional_mapper():
    captured = {}

    def mapper(chunks, pages, settings, **kwargs):
        captured["settings"] = settings
        captured.update(kwargs)
        return [
            ExtractionJobResult(
                chunk_id="chunk_001",
                extract=SectionExtract.model_validate(_valid_payload(chunk_id="chunk_001")),
                response_schema_validation_passed=True,
                citation_validation_passed=True,
            )
        ]

    result = run_core_analysis(
        document=_document(),
        chunks=[_chunk()],
        document_hash="hash-a",
        settings=_settings(),
        mapper=mapper,
    )

    assert captured["max_attempts"] == 1
    assert captured["stop_on_first_failure"] is True
    assert result.merged.model == "moonshotai/kimi-k2.7-code"
    assert result.ready_for_synthesis


def test_store_analysis_state_marks_partial_failure_until_all_chunks_pass():
    chunks = [_chunk("chunk_001"), _chunk("chunk_002")]

    def mapper(chunks, pages, settings, **kwargs):
        return [
            ExtractionJobResult(
                chunk_id="chunk_001",
                extract=SectionExtract.model_validate(_valid_payload(chunk_id="chunk_001")),
                response_schema_validation_passed=True,
                citation_validation_passed=True,
            ),
            ExtractionJobResult(
                chunk_id="chunk_002",
                extract=None,
                error="response schema validation failed",
                failure_category="response_schema",
            ),
        ]

    result = run_doubleword_analysis(
        document=_document(),
        chunks=chunks,
        document_hash="hash-a",
        settings=_settings(),
        mapper=mapper,
    )
    session_state = {}
    store_analysis_state(session_state, result)

    assert session_state["analysis_status"] == "partial_failure"
    assert result.processed_chunk_count == 1
    assert not result.ready_for_synthesis


def test_readiness_requires_all_three_semantic_chunks():
    extracts = [
        SectionExtract.model_validate(_valid_payload(chunk_id="chunk_001", pages=[2])),
        SectionExtract.model_validate(_valid_payload(chunk_id="chunk_002", pages=[3])),
    ]
    merged = merge_section_extracts(extracts, prompt_version="v1", model="m", document_hash="h")
    result = AnalysisPipelineResult(
        cache_key="cache",
        map_results=[
            ExtractionJobResult(
                chunk_id="chunk_001",
                extract=extracts[0],
                response_schema_validation_passed=True,
                citation_validation_passed=True,
            ),
            ExtractionJobResult(
                chunk_id="chunk_002",
                extract=extracts[1],
                response_schema_validation_passed=True,
                citation_validation_passed=True,
            ),
            ExtractionJobResult(
                chunk_id="chunk_003",
                extract=None,
                error="not run",
                failure_category="response_schema",
            ),
        ],
        merged=merged,
        required_chunk_count=3,
    )

    assert result.processed_chunk_count == 2
    assert not result.ready_for_synthesis
    assert result.analysis_status == "partial_failure"


def test_partial_failure_warning_presentation_copy():
    display = analysis_display_state(passed_count=1, required_count=2, partial_failure=True)

    assert display["tone"] == "warning"
    assert display["message"] == "Section extraction partially completed"
    assert display["status"] == "1 of 2 sections passed"
    assert display["readiness"] == "Not ready for synthesis"


def test_ready_for_synthesis_only_when_every_required_chunk_passes():
    display = analysis_display_state(passed_count=0, required_count=2, partial_failure=True)

    assert display["message"] == "Section extraction partially completed"
    assert display["status"] == "0 of 2 sections passed"
    assert display["readiness"] == "Not ready for synthesis"


def test_duplicate_warning_prevention_has_single_persistent_partial_message():
    display = analysis_display_state(passed_count=1, required_count=2, partial_failure=True)

    warning_messages = [display["message"]]
    assert warning_messages.count("Section extraction partially completed") == 1


def test_citation_count_terms_are_consistent():
    merged = merge_section_extracts(
        [SectionExtract.model_validate(_valid_payload())],
        prompt_version="v1",
        model="m",
        document_hash="h",
    )
    from sagebrief.merge import analysis_counts

    counts = analysis_counts(merged)

    assert "unique_citation_count" in counts
    assert "citation_reference_count" in counts
    assert counts["citation_reference_count"] >= counts["unique_citation_count"]


def test_actor_versus_resource_classification_is_preserved():
    payload = _valid_payload()
    payload["actors"].append(
        {
            "name": "Stablecoins",
            "actor_type": "resource",
            "role": "Reserve-backed token resource.",
            "page": 1,
            "quote": "This paper studies a reserve-backed stablecoin system.",
        }
    )
    payload["resources"].append(
        {
            "name": "Reserves",
            "entity_type": "resource",
            "description": "Reserve assets supporting redemption.",
            "page": 2,
            "quote": "Redemption at par is supported by reserves.",
        }
    )

    merged = merge_section_extracts(
        [SectionExtract.model_validate(payload)],
        prompt_version="v1",
        model="m",
        document_hash="h",
    )

    assert [actor.title for actor in merged.actors] == ["Issuer"]
    assert {resource.title for resource in merged.resources} == {"Reserves", "Stablecoins"}


def test_stage4_controls_do_not_corrupt_stage3_success_on_exception(monkeypatch, fixtures_dir):
    import app

    fake_st = FakeStreamlit()
    fake_st.clicked_labels = set()
    monkeypatch.setattr(app, "st", fake_st)

    extraction = extract_upload_to_pipeline((fixtures_dir / "minimal.pdf").read_bytes(), filename="minimal.pdf")
    session_state = fake_st.session_state
    app.store_extraction_state(session_state, extraction)
    app._ensure_session_defaults()

    extract_one = SectionExtract.model_validate(_valid_payload(chunk_id="chunk_001"))
    extract_two = SectionExtract.model_validate(_valid_payload(chunk_id="chunk_002"))
    merged = merge_section_extracts(
        [extract_one, extract_two],
        prompt_version="v1",
        model="doubleword-model",
        document_hash=extraction.document_hash,
    )
    analysis_result = AnalysisPipelineResult(
        cache_key="analysis-cache",
        map_results=[
            ExtractionJobResult(
                chunk_id="chunk_001",
                extract=extract_one,
                response_schema_validation_passed=True,
                citation_validation_passed=True,
            ),
            ExtractionJobResult(
                chunk_id="chunk_002",
                extract=extract_two,
                response_schema_validation_passed=True,
                citation_validation_passed=True,
            ),
        ],
        merged=merged,
        required_chunk_count=2,
    )

    monkeypatch.setattr(app, "run_core_analysis", lambda **_kwargs: analysis_result)
    kimi_calls = 0

    def broken_synthesis(**_kwargs):
        nonlocal kimi_calls
        kimi_calls += 1
        raise SynthesisError(
            "schema validation",
            "synthetic synthesis failure",
            finish_reason="stop",
            prompt_tokens=101,
            completion_tokens=202,
            total_tokens=303,
        )

    monkeypatch.setattr(app, "synthesize_briefing_with_kimi", broken_synthesis)

    app._run_analysis(extraction.document, extraction.chunks, _settings())

    assert session_state["analysis_status"] == "ready_for_synthesis"
    assert session_state["analysis_result"] is analysis_result
    assert app._analysis_ready_for_synthesis()

    app._render_synthesis_controls(extraction.document, _settings())

    assert "Generate briefing" in fake_st.buttons
    assert kimi_calls == 0
    assert session_state["analysis_result"] is analysis_result

    fake_st.clicked_labels = {"Generate briefing"}
    app._render_synthesis_controls(extraction.document, _settings())

    assert kimi_calls == 1
    assert session_state["synthesis_status"] == "failed"
    assert session_state["synthesis_initial_kimi_calls"] == 1
    assert session_state["synthesis_automatic_kimi_retries"] == 0
    assert session_state["synthesis_validation_repairs"] == 0
    assert session_state["synthesis_attempt"]["status"] == "failed"
    assert session_state["synthesis_attempt"]["terminal_stage"] == "schema validation"
    assert session_state["synthesis_finish_reason"] == "stop"
    assert session_state["synthesis_prompt_tokens"] == 101
    assert session_state["synthesis_completion_tokens"] == 202
    assert session_state["synthesis_total_tokens"] == 303
    assert session_state["analysis_status"] == "ready_for_synthesis"
    assert session_state["analysis_result"] is analysis_result
    assert session_state["section_map_results"] == analysis_result.map_results
    assert session_state["merged_analysis"] == analysis_result.merged

    app._ensure_session_defaults()

    assert session_state["analysis_result"] is analysis_result
    assert session_state["analysis_status"] == "ready_for_synthesis"


def test_stage4_generate_click_runs_once_and_rerender_uses_cache(monkeypatch, fixtures_dir):
    import app

    fake_st = FakeStreamlit()
    monkeypatch.setattr(app, "st", fake_st)

    extraction = extract_upload_to_pipeline((fixtures_dir / "minimal.pdf").read_bytes(), filename="minimal.pdf")
    session_state = fake_st.session_state
    app.store_extraction_state(session_state, extraction)
    app._ensure_session_defaults()

    extract_one = SectionExtract.model_validate(_valid_payload(chunk_id="chunk_001"))
    extract_two = SectionExtract.model_validate(_valid_payload(chunk_id="chunk_002"))
    merged = merge_section_extracts(
        [extract_one, extract_two],
        prompt_version="v1",
        model="doubleword-model",
        document_hash=extraction.document_hash,
    )
    analysis_result = AnalysisPipelineResult(
        cache_key="analysis-cache",
        map_results=[
            ExtractionJobResult(
                chunk_id="chunk_001",
                extract=extract_one,
                response_schema_validation_passed=True,
                citation_validation_passed=True,
            ),
            ExtractionJobResult(
                chunk_id="chunk_002",
                extract=extract_two,
                response_schema_validation_passed=True,
                citation_validation_passed=True,
            ),
        ],
        merged=merged,
        required_chunk_count=2,
    )
    store_analysis_state(session_state, analysis_result)
    briefing_payload = load_json(fixtures_dir / "valid_briefing.json")
    briefing = validate_briefing_payload(
        briefing_payload,
        pages=extraction.document.pages,
        filename=extraction.document.filename,
        page_count=extraction.document.page_count,
    )
    calls = 0

    def successful_synthesis(**_kwargs):
        nonlocal calls
        calls += 1
        return SynthesisResult(
            briefing=briefing,
            cache_key="stage4-cache",
            finish_reason="stop",
            prompt_tokens=111,
            completion_tokens=222,
            total_tokens=333,
        )

    monkeypatch.setattr(app, "synthesize_briefing_with_kimi", successful_synthesis)
    monkeypatch.setattr(app, "synthesis_cache_key", lambda **_kwargs: "stage4-cache")

    app._render_synthesis_controls(extraction.document, _settings())

    assert "Generate briefing" in fake_st.buttons
    assert calls == 0

    fake_st.clicked_labels = {"Generate briefing"}
    app._render_synthesis_controls(extraction.document, _settings())

    assert calls == 1
    assert session_state["synthesis_status"] == "passed"
    assert session_state["briefing"] is briefing
    assert session_state["synthesis_finish_reason"] == "stop"
    assert session_state["synthesis_prompt_tokens"] == 111
    assert session_state["synthesis_completion_tokens"] == 222
    assert session_state["synthesis_total_tokens"] == 333
    assert session_state["synthesis_initial_kimi_calls"] == 1
    assert session_state["synthesis_automatic_kimi_retries"] == 0
    assert session_state["synthesis_validation_repairs"] == 0
    assert session_state["synthesis_attempt"]["status"] == "completed"
    assert session_state["synthesis_attempt"]["terminal_stage"] == "completed"
    assert session_state["analysis_status"] == "ready_for_synthesis"
    assert not any("validation repair" in item for item in fake_st.captions)

    fake_st.clicked_labels = set()
    app._render_synthesis_controls(extraction.document, _settings())

    assert calls == 1
    assert any("Briefing generated from validated section analysis." in item for item in fake_st.captions)


def test_stage4_transport_exception_after_generate_counts_one_call(monkeypatch, fixtures_dir):
    import app

    fake_st = FakeStreamlit()
    monkeypatch.setattr(app, "st", fake_st)

    extraction, analysis_result, _briefing = _ready_stage4_state(fixtures_dir)
    app.store_extraction_state(fake_st.session_state, extraction)
    store_analysis_state(fake_st.session_state, analysis_result)
    fake_st.session_state["analysis_state_version"] = app.ANALYSIS_STATE_VERSION
    app._ensure_session_defaults()

    def transport_failure(**_kwargs):
        raise RuntimeError("synthetic transport failure")

    monkeypatch.setattr(app, "synthesize_briefing_with_kimi", transport_failure)
    monkeypatch.setattr(app, "synthesis_cache_key", lambda **_kwargs: "stage4-cache")

    fake_st.clicked_labels = {"Generate briefing"}
    app._render_synthesis_controls(extraction.document, _settings())

    assert fake_st.session_state["synthesis_status"] == "failed"
    assert fake_st.session_state["synthesis_initial_kimi_calls"] == 1
    assert fake_st.session_state["synthesis_automatic_kimi_retries"] == 0
    assert fake_st.session_state["synthesis_validation_repairs"] == 0
    assert fake_st.session_state["synthesis_attempt"]["terminal_stage"] == "RuntimeError"
    assert fake_st.session_state["analysis_status"] == "ready_for_synthesis"


def test_stage4_second_explicit_generate_creates_distinct_attempt(monkeypatch, fixtures_dir):
    import app

    fake_st = FakeStreamlit()
    monkeypatch.setattr(app, "st", fake_st)

    extraction, analysis_result, _briefing = _ready_stage4_state(fixtures_dir)
    app.store_extraction_state(fake_st.session_state, extraction)
    store_analysis_state(fake_st.session_state, analysis_result)
    fake_st.session_state["analysis_state_version"] = app.ANALYSIS_STATE_VERSION
    app._ensure_session_defaults()
    calls = 0

    def failing_synthesis(**_kwargs):
        nonlocal calls
        calls += 1
        raise SynthesisError("schema validation", f"synthetic failure {calls}")

    monkeypatch.setattr(app, "synthesize_briefing_with_kimi", failing_synthesis)
    monkeypatch.setattr(app, "synthesis_cache_key", lambda **_kwargs: "stage4-cache")

    fake_st.clicked_labels = {"Generate briefing"}
    app._render_synthesis_controls(extraction.document, _settings())
    first_id = fake_st.session_state["synthesis_attempt"]["attempt_id"]

    app._render_synthesis_controls(extraction.document, _settings())
    second_id = fake_st.session_state["synthesis_attempt"]["attempt_id"]

    assert calls == 2
    assert first_id != second_id
    history_ids = [item["attempt_id"] for item in fake_st.session_state["synthesis_attempt_history"]]
    assert history_ids == [first_id, second_id]
    assert fake_st.session_state["analysis_status"] == "ready_for_synthesis"


def test_stage4_stage3_retry_metadata_does_not_affect_synthesis_label(monkeypatch, fixtures_dir):
    import app

    fake_st = FakeStreamlit()
    monkeypatch.setattr(app, "st", fake_st)

    extraction, analysis_result, briefing = _ready_stage4_state(fixtures_dir)
    retried_result = with_user_retry_count(analysis_result.map_results[0], 1)
    analysis_result = AnalysisPipelineResult(
        cache_key=analysis_result.cache_key,
        map_results=[retried_result, *analysis_result.map_results[1:]],
        merged=analysis_result.merged,
        required_chunk_count=analysis_result.required_chunk_count,
    )
    app.store_extraction_state(fake_st.session_state, extraction)
    store_analysis_state(fake_st.session_state, analysis_result)
    fake_st.session_state["analysis_state_version"] = app.ANALYSIS_STATE_VERSION
    app._ensure_session_defaults()
    calls = 0

    def successful_synthesis(**_kwargs):
        nonlocal calls
        calls += 1
        return SynthesisResult(briefing=briefing, cache_key="stage4-cache")

    monkeypatch.setattr(app, "synthesize_briefing_with_kimi", successful_synthesis)
    monkeypatch.setattr(app, "synthesis_cache_key", lambda **_kwargs: "stage4-cache")

    fake_st.clicked_labels = {"Generate briefing"}
    app._render_synthesis_controls(extraction.document, _settings())

    assert calls == 1
    assert fake_st.session_state["synthesis_status"] == "passed"
    assert fake_st.session_state["synthesis_validation_repairs"] == 0
    assert not any("validation repair" in item for item in fake_st.captions)


def test_stage4_impossible_repair_metadata_is_rejected(monkeypatch, fixtures_dir):
    import app

    fake_st = FakeStreamlit()
    monkeypatch.setattr(app, "st", fake_st)

    extraction, analysis_result, briefing = _ready_stage4_state(fixtures_dir)
    app.store_extraction_state(fake_st.session_state, extraction)
    store_analysis_state(fake_st.session_state, analysis_result)
    fake_st.session_state["analysis_state_version"] = app.ANALYSIS_STATE_VERSION
    app._ensure_session_defaults()

    def impossible_synthesis(**_kwargs):
        return SynthesisResult(
            briefing=briefing,
            cache_key="stage4-cache",
            repair_used=True,
            validation_repairs=1,
        )

    monkeypatch.setattr(app, "synthesize_briefing_with_kimi", impossible_synthesis)
    monkeypatch.setattr(app, "synthesis_cache_key", lambda **_kwargs: "stage4-cache")

    fake_st.clicked_labels = {"Generate briefing"}
    app._render_synthesis_controls(extraction.document, _settings())

    assert fake_st.session_state["synthesis_status"] == "failed"
    assert fake_st.session_state["briefing"] is None
    assert "internal-state error" in fake_st.session_state["synthesis_error"]
    assert not any("Briefing generated after" in item for item in fake_st.captions)


def test_stage4_legacy_synthesis_state_is_invalidated(monkeypatch, fixtures_dir):
    import app

    fake_st = FakeStreamlit()
    monkeypatch.setattr(app, "st", fake_st)

    extraction, analysis_result, briefing = _ready_stage4_state(fixtures_dir)
    app.store_extraction_state(fake_st.session_state, extraction)
    store_analysis_state(fake_st.session_state, analysis_result)
    fake_st.session_state["analysis_state_version"] = app.ANALYSIS_STATE_VERSION
    fake_st.session_state["briefing"] = briefing
    fake_st.session_state["briefing_result"] = briefing
    fake_st.session_state["synthesis_cache_key"] = "old-cache"
    fake_st.session_state["synthesis_state_version"] = "legacy"
    fake_st.session_state["synthesis_validation_repairs"] = 1

    app._ensure_session_defaults()

    assert fake_st.session_state["briefing"] is None
    assert fake_st.session_state["briefing_result"] is None
    assert fake_st.session_state["synthesis_status"] == "failed"
    assert "stale or incompatible synthesis state" in fake_st.session_state["synthesis_error"]


def test_stage4_build_fingerprint_mismatch_invalidates_stale_synthesis(monkeypatch, fixtures_dir):
    import app

    fake_st = FakeStreamlit()
    monkeypatch.setattr(app, "st", fake_st)

    extraction, analysis_result, briefing = _ready_stage4_state(fixtures_dir)
    app.store_extraction_state(fake_st.session_state, extraction)
    store_analysis_state(fake_st.session_state, analysis_result)
    fake_st.session_state["analysis_state_version"] = app.ANALYSIS_STATE_VERSION
    fake_st.session_state["briefing"] = briefing
    fake_st.session_state["briefing_result"] = briefing
    fake_st.session_state["synthesis_cache_key"] = "stage4-cache"
    fake_st.session_state["synthesis_state_version"] = app.SYNTHESIS_STATE_VERSION
    fake_st.session_state["synthesis_contract_version"] = app.SYNTHESIS_CONTRACT_VERSION
    fake_st.session_state["synthesis_build_fingerprint"] = "old-fingerprint"
    fake_st.session_state["synthesis_validation_repairs"] = 0
    fake_st.session_state["synthesis_automatic_kimi_retries"] = 0

    app._ensure_session_defaults()

    assert fake_st.session_state["briefing"] is None
    assert fake_st.session_state["synthesis_status"] == "failed"


def test_runtime_provenance_points_to_active_files(monkeypatch):
    import app

    fake_st = FakeStreamlit()
    monkeypatch.setattr(app, "st", fake_st)

    provenance = app._runtime_provenance()

    assert provenance["app_path"].endswith("app.py")
    assert provenance["synthesis_path"].endswith("synthesis.py")
    assert provenance["aiand_path"].endswith("aiand.py")
    assert len(provenance["app_sha256"]) == 64
    assert len(provenance["synthesis_sha256"]) == 64
    assert len(provenance["aiand_sha256"]) == 64


def _ready_stage4_state(fixtures_dir):
    extraction = extract_upload_to_pipeline((fixtures_dir / "minimal.pdf").read_bytes(), filename="minimal.pdf")
    extract_one = SectionExtract.model_validate(_valid_payload(chunk_id="chunk_001"))
    extract_two = SectionExtract.model_validate(_valid_payload(chunk_id="chunk_002"))
    merged = merge_section_extracts(
        [extract_one, extract_two],
        prompt_version="v1",
        model="doubleword-model",
        document_hash=extraction.document_hash,
    )
    analysis_result = AnalysisPipelineResult(
        cache_key="analysis-cache",
        map_results=[
            ExtractionJobResult(
                chunk_id="chunk_001",
                extract=extract_one,
                response_schema_validation_passed=True,
                citation_validation_passed=True,
            ),
            ExtractionJobResult(
                chunk_id="chunk_002",
                extract=extract_two,
                response_schema_validation_passed=True,
                citation_validation_passed=True,
            ),
        ],
        merged=merged,
        required_chunk_count=2,
    )
    briefing = validate_briefing_payload(
        load_json(fixtures_dir / "valid_briefing.json"),
        pages=extraction.document.pages,
        filename=extraction.document.filename,
        page_count=extraction.document.page_count,
    )
    return extraction, analysis_result, briefing


class FakeOpenAIClient:
    def __init__(self, responses, finish_reasons=None, usage=None):
        self.responses = list(responses)
        self.finish_reasons = list(finish_reasons or [])
        self.usage = usage
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        response = self.responses.pop(0)
        finish_reason = self.finish_reasons.pop(0) if self.finish_reasons else "stop"
        if isinstance(response, Exception):
            raise response
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=response), finish_reason=finish_reason)],
            usage=self.usage,
        )


class FakeDeadlineSubprocess:
    def __init__(self):
        self.killed = False
        self.returncode = None

    def kill(self):
        self.killed = True

    def communicate(self, _input=None, timeout=None):
        if not self.killed:
            raise doubleword.subprocess.TimeoutExpired("python", timeout)
        self.returncode = -9
        return "", ""


class FakeStreamlit:
    def __init__(self):
        self.session_state = {}
        self.captions = []
        self.markdowns = []
        self.writes = []
        self.buttons = []
        self.clicked_labels = set()

    def expander(self, _label, **_kwargs):
        return self

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc, _tb):
        return False

    def caption(self, value):
        self.captions.append(str(value))

    def markdown(self, value, **_kwargs):
        self.markdowns.append(str(value))

    def write(self, value):
        self.writes.append(str(value))

    def columns(self, count):
        return [self for _ in range(count)]

    def metric(self, label, value):
        self.writes.append(f"{label}: {value}")

    def empty(self):
        return self

    def info(self, value):
        self.captions.append(str(value))

    def success(self, value):
        self.captions.append(str(value))

    def warning(self, value):
        self.captions.append(str(value))

    def error(self, value):
        self.captions.append(str(value))

    def button(self, label, **_kwargs):
        self.buttons.append(label)
        return label in self.clicked_labels

    def spinner(self, _label):
        return self


def _settings(*, max_parallel: int = 4, model: str = "doubleword-model") -> Settings:
    return Settings(
        daytona_api_key=None,
        aiand_api_key=None,
        aiand_base_url=None,
        aiand_model="moonshotai/kimi-k2.7-code",
        doubleword_api_key="test-key",
        doubleword_base_url="https://example.invalid/v1",
        doubleword_model=model,
        nosana_api_key=None,
        nosana_base_url="https://example.invalid",
        request_timeout_seconds=30,
        max_parallel_extractions=max_parallel,
        aiand_synthesis_max_completion_tokens=1024,
    )


def _pages() -> list[PageText]:
    page_one = (
        "This paper studies a reserve-backed stablecoin system. "
        "The issuer creates tokens when users deposit cash. "
        "Custodians hold reserve assets. "
        "A stablecoin issuer is the entity that creates tokens."
    )
    page_two = (
        "Users redeem tokens for cash. "
        "Liquidity stress can slow redemption. "
        "Redemption at par is supported by reserves. "
        "The paper does not quantify run scenarios."
    )
    return [
        PageText(page=1, text=page_one, char_count=len(page_one)),
        PageText(page=2, text=page_two, char_count=len(page_two)),
    ]


def _capacity_pages() -> list[PageText]:
    title = "Stablecoin briefing\nTitle page"
    page_two = " ".join(
        f"Issuer sentence {index} describes reserves, redemption, stablecoin claims, and stakeholder risks."
        for index in range(26)
    )
    page_three = " ".join(
        f"Custodian sentence {index} describes tokens, market makers, failures, assumptions, and liquidity."
        for index in range(46)
    )
    return [
        PageText(page=1, text=title, char_count=len(title)),
        PageText(page=2, text=page_two, char_count=len(page_two)),
        PageText(page=3, text=page_three, char_count=len(page_three)),
    ]


def _chunk(chunk_id: str = "chunk_001") -> TextChunk:
    text = "[[page 1]]\n" + _pages()[0].text + "\n[[page 2]]\n" + _pages()[1].text
    return TextChunk(id=chunk_id, pages=[1, 2], text=text, char_count=len(text))


def _title_only_pages() -> list[PageText]:
    text = "Stablecoin Systems\nWorking paper title page\nJuly 2026"
    return [PageText(page=1, text=text, char_count=len(text))]


def _title_only_chunk() -> TextChunk:
    text = "[[page 1]]\n" + _title_only_pages()[0].text
    return TextChunk(id="chunk_001", pages=[1], text=text, char_count=len(text))


def _mixed_title_substantive_chunk() -> TextChunk:
    title = "Stablecoin Systems\nWorking paper title page\nJuly 2026"
    substantive = (
        "Stablecoin systems involve issuers, users, custodians, reserve assets, redemption rights, "
        "market trading, governance choices, operational controls, liquidity management, and failure "
        "modes. The document explains how token issuance can follow deposits, how reserves may support "
        "redemption, how stakeholders depend on custody arrangements, and how historical failures can "
        "reveal weaknesses in disclosure, collateral quality, and liquidity under stress."
    )
    text = "[[page 1]]\n" + title + "\n[[page 2]]\n" + substantive
    return TextChunk(id="chunk_001", pages=[1, 2], text=text, char_count=len(text))


def _document():
    pages = _pages()
    return SimpleNamespace(filename="test.pdf", page_count=2, total_chars=sum(page.char_count for page in pages), pages=pages)


def _fake_usage():
    return SimpleNamespace(prompt_tokens=123, completion_tokens=666, total_tokens=789)


def _empty_provider_payload(chunk: TextChunk, *, disposition: str = "supported_content") -> dict:
    payload = {
        "chunk_id": chunk.id,
        "pages": chunk.pages,
        "extraction_disposition": disposition,
        "no_relevant_reason": None,
        "document_profile": None,
        "actors": [],
        "resources": [],
        "actor_relationships": [],
        "claims": [],
        "mechanisms": [],
        "mechanism_relationships": [],
        "evidence": [],
        "assumptions": [],
        "risks": [],
        "metrics": [],
        "uncertainties": [],
        "glossary_terms": [],
    }
    if disposition == "no_relevant_content":
        payload["no_relevant_reason"] = "title_or_cover_page"
    return payload


def _empty_canonical_payload(chunk: TextChunk) -> dict:
    payload = _empty_provider_payload(chunk)
    payload.pop("extraction_disposition", None)
    payload.pop("no_relevant_reason", None)
    return payload


def _provider_payload_from_canonical(payload: dict, *, chunk: TextChunk | None = None) -> dict:
    chunk = chunk or _chunk(payload.get("chunk_id", "chunk_001"))
    converted = json.loads(json.dumps(payload))
    converted["extraction_disposition"] = "supported_content"
    converted["no_relevant_reason"] = None

    def convert_source_item(item: dict) -> dict:
        page = item.pop("page")
        quote = item.pop("quote")
        item["evidence_ids"] = [_evidence_id_for_quote(quote, page=page, chunk=chunk)]
        return item

    if converted.get("document_profile") is not None:
        converted["document_profile"] = convert_source_item(converted["document_profile"])

    for field_name in (
        "actors",
        "resources",
        "actor_relationships",
        "claims",
        "mechanisms",
        "mechanism_relationships",
        "assumptions",
        "risks",
        "metrics",
        "uncertainties",
        "glossary_terms",
    ):
        converted[field_name] = [convert_source_item(item) for item in converted.get(field_name, [])]
    converted["evidence"] = [
        {"evidence_ids": [_evidence_id_for_quote(item["quote"], page=item["page"], chunk=chunk)]}
        for item in converted.get("evidence", [])
    ]
    return converted


def _evidence_id_for_quote(quote: str, *, page: int = 1, chunk: TextChunk | None = None) -> str:
    chunk = chunk or _chunk()
    for passage in build_evidence_registry(chunk):
        if passage.page == page and quote in passage.text:
            return passage.evidence_id
    raise AssertionError("test fixture quote was not found in evidence registry")


def _valid_payload(*, chunk_id: str = "chunk_001", pages: list[int] | None = None) -> dict:
    return {
        "chunk_id": chunk_id,
        "pages": pages or [1, 2],
        "document_profile": {
            "document_type": "stablecoin paper",
            "purpose": "Explain a reserve-backed stablecoin system for meeting review.",
            "structure_summary": "Overview, minting, redemption, risks, and terms.",
            "page": 1,
            "quote": "This paper studies a reserve-backed stablecoin system.",
        },
        "actors": [
            {
                "name": "Issuer",
                "actor_type": "issuer",
                "role": "Creates tokens when users deposit cash.",
                "page": 1,
                "quote": "The issuer creates tokens when users deposit cash.",
            }
        ],
        "resources": [],
        "actor_relationships": [
            {
                "source": "Issuer",
                "target": "Tokens",
                "relationship": "creates",
                "page": 1,
                "quote": "The issuer creates tokens when users deposit cash.",
            }
        ],
        "claims": [
            {
                "statement": "The issuer creates tokens when users deposit cash.",
                "claim_type": "mechanistic",
                "page": 1,
                "quote": "The issuer creates tokens when users deposit cash.",
            }
        ],
        "mechanisms": [
            {
                "label": "Mint tokens",
                "relation": "cash deposit enables issuance",
                "page": 1,
                "quote": "The issuer creates tokens when users deposit cash.",
            }
        ],
        "mechanism_relationships": [
            {
                "source": "User deposit",
                "target": "Token minting",
                "relationship": "enables",
                "page": 1,
                "quote": "The issuer creates tokens when users deposit cash.",
            }
        ],
        "evidence": [
            {
                "page": 2,
                "quote": "Users redeem tokens for cash.",
            }
        ],
        "assumptions": [
            {
                "statement": "Reserves support redemption at par.",
                "page": 2,
                "quote": "Redemption at par is supported by reserves.",
            }
        ],
        "risks": [
            {
                "title": "Liquidity stress",
                "description": "Liquidity stress can slow redemption.",
                "trade_off": "Fast exits depend on liquidity.",
                "page": 2,
                "quote": "Liquidity stress can slow redemption.",
            }
        ],
        "metrics": [
            {
                "name": "Redemption at par",
                "definition": "Redemption at par is supported by reserves.",
                "value": "par",
                "unit": None,
                "page": 2,
                "quote": "Redemption at par is supported by reserves.",
            }
        ],
        "uncertainties": [
            {
                "issue": "Run scenarios",
                "why_uncertain": "The paper does not quantify run scenarios.",
                "page": 2,
                "quote": "The paper does not quantify run scenarios.",
            }
        ],
        "glossary_terms": [
            {
                "term": "Issuer",
                "definition": "The entity that creates tokens.",
                "page": 1,
                "quote": "A stablecoin issuer is the entity that creates tokens.",
            }
        ],
    }
