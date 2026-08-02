from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace

import httpx
import pytest

from sagebrief.config import Settings
from sagebrief.integrations import doubleword
from sagebrief.integrations.doubleword import (
    ExtractionJobResult,
    StructuralDiagnostic,
    adapt_provider_section_payload,
    build_section_extract_messages,
    citation_validation_status,
    extract_section,
    map_sections_through_doubleword,
    parse_provider_json_object,
    response_schema_status,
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
    store_analysis_state,
)


def test_valid_section_extract_response_and_json_mode_request():
    client = FakeOpenAIClient([json.dumps(_valid_payload())])

    result = extract_section(client, "doubleword-model", _chunk(), _pages(), json_mode=True)

    assert result.passed
    assert result.extract is not None
    assert result.extract.chunk_id == "chunk_001"
    assert result.retry_count == 0
    assert client.calls[0]["response_format"] == {"type": "json_object"}
    assert client.calls[0]["model"] == "doubleword-model"


def test_successful_result_has_structural_diagnostic_statuses():
    client = FakeOpenAIClient([json.dumps(_valid_payload())])

    result = extract_section(client, "model", _chunk(), _pages(), json_mode=True)

    assert result.passed
    assert result.structural_diagnostic is not None
    assert result.structural_diagnostic.failure_stage == "none"
    assert response_schema_status(result) == "passed"
    assert citation_validation_status(result) == "passed"


def test_fenced_json_is_parsed_before_validation():
    payload = "```json\n" + json.dumps(_valid_payload()) + "\n```"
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
    payload = _valid_payload()
    payload["chunkId"] = payload.pop("chunk_id")
    payload["documentProfile"] = payload.pop("document_profile")
    payload["actorRelationships"] = payload.pop("actor_relationships")
    payload["mechanismRelationships"] = payload.pop("mechanism_relationships")
    payload["glossaryTerms"] = payload.pop("glossary_terms")
    payload["actors"][0]["actorType"] = payload["actors"][0].pop("actor_type")
    payload["claims"][0]["claimType"] = payload["claims"][0].pop("claim_type")
    payload["risks"][0]["tradeOff"] = payload["risks"][0].pop("trade_off")

    client = FakeOpenAIClient([json.dumps(payload)])
    result = extract_section(client, "model", _chunk(), _pages(), json_mode=True)

    assert result.passed
    assert result.extract is not None
    assert result.extract.actors[0].actor_type == "issuer"


def test_adapter_moves_resource_like_actor_to_resources_without_changing_quote():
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

    client = FakeOpenAIClient([json.dumps(payload)])
    result = extract_section(client, "model", _chunk(), _pages(), json_mode=True)

    assert result.passed
    assert result.extract is not None
    assert [actor.name for actor in result.extract.actors] == ["Issuer"]
    assert [resource.name for resource in result.extract.resources] == ["Stablecoins"]
    assert result.extract.resources[0].quote == "This paper studies a reserve-backed stablecoin system."


def test_build_section_extract_messages_include_required_context():
    messages = build_section_extract_messages(_chunk(), strict_json_only=False)
    text = "\n".join(message["content"] for message in messages)

    assert "Chunk ID: chunk_001" in text
    assert "Chunk pages: [1, 2]" in text
    assert "[[page 1]]" in text
    assert "Do not use outside knowledge" in text
    assert "Do not generate discussion questions" in text
    assert '"resources":[]' in text
    assert '"actor_relationships":[]' in text
    assert '"mechanism_relationships":[]' in text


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
    client = FakeOpenAIClient(["not json", json.dumps(_valid_payload())])

    result = extract_section(client, "model", _chunk(), _pages(), json_mode=True)

    assert result.passed
    assert result.retry_count == 1
    assert len(client.calls) == 2


def test_transport_connection_failure_retries_before_validation(monkeypatch):
    monkeypatch.setattr(doubleword.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(doubleword.random, "uniform", lambda _low, _high: 0)
    client = FakeOpenAIClient([httpx.ConnectError("connect failed"), json.dumps(_valid_payload())])

    result = extract_section(client, "model", _chunk(), _pages(), json_mode=True, max_attempts=1)

    assert result.passed
    assert len(client.calls) == 2


def test_pydantic_validation_failure_retries_once():
    client = FakeOpenAIClient([json.dumps({"chunk_id": "chunk_001"}), json.dumps(_valid_payload())])

    result = extract_section(client, "model", _chunk(), _pages(), json_mode=True)

    assert result.passed
    assert result.retry_count == 1
    assert len(client.calls) == 2


def test_extra_fields_remain_schema_failures():
    payload = _valid_payload()
    payload["unexpected"] = {"nested": "redacted"}
    client = FakeOpenAIClient([json.dumps(payload), json.dumps(payload)])

    result = extract_section(client, "model", _chunk(), _pages(), json_mode=True)

    assert not result.passed
    assert result.failure_category == "response_schema"
    assert result.structural_diagnostic is not None
    assert result.structural_diagnostic.failure_stage == "schema"
    assert any(issue.path == "unexpected" and issue.issue == "extra field" for issue in result.schema_validation_issues)


def test_failed_result_has_structural_diagnostic_statuses():
    payload = _valid_payload()
    payload["unexpected"] = {"nested": "redacted"}
    client = FakeOpenAIClient([json.dumps(payload), json.dumps(payload)])

    result = extract_section(client, "model", _chunk(), _pages(), json_mode=True)

    assert not result.passed
    assert result.structural_diagnostic is not None
    assert result.structural_diagnostic.failure_stage == "schema"
    assert response_schema_status(result) == "failed"
    assert citation_validation_status(result) == "not run"


def test_wrong_nested_types_report_sanitized_paths_and_types():
    payload = _valid_payload()
    payload["actors"][0]["page"] = "one"
    payload["claims"] = {"statement": "not an array"}
    client = FakeOpenAIClient([json.dumps(payload), json.dumps(payload)])

    result = extract_section(client, "model", _chunk(), _pages(), json_mode=True)

    assert not result.passed
    assert result.failure_category == "response_schema"
    issue_map = {issue.path: issue for issue in result.schema_validation_issues}
    assert issue_map["actors.0.page"].expected_type == "integer"
    assert issue_map["actors.0.page"].received_type == "string"
    assert issue_map["claims"].expected_type == "array"
    assert issue_map["claims"].received_type == "object"


def test_truncated_completion_is_detected_before_json_parse():
    client = FakeOpenAIClient([json.dumps(_valid_payload())[:80]], finish_reasons=["length"])

    result = extract_section(client, "model", _chunk(), _pages(), json_mode=True)

    assert not result.passed
    assert result.failure_category == "truncated_completion"
    assert result.structural_diagnostic is not None
    assert result.structural_diagnostic.failure_stage == "transport"
    assert result.structural_diagnostic.finish_reason == "length"
    assert len(client.calls) == 1
    assert response_schema_status(result) == "not run"
    assert citation_validation_status(result) == "not run"


def test_invalid_page_citation_is_rejected_after_retry():
    payload = _valid_payload()
    payload["actors"][0]["page"] = 3
    client = FakeOpenAIClient([json.dumps(payload), json.dumps(payload)])

    result = extract_section(client, "model", _chunk(), _pages(), json_mode=True)

    assert not result.passed
    assert result.failure_category == "citation_validation"
    assert result.response_schema_validation_passed is True
    assert result.citation_validation_passed is False


def test_quotation_not_found_on_cited_page_is_rejected():
    payload = _valid_payload()
    payload["claims"][0]["quote"] = "This sentence is not in the source PDF page."
    client = FakeOpenAIClient([json.dumps(payload), json.dumps(payload)])

    result = extract_section(client, "model", _chunk(), _pages(), json_mode=True)

    assert not result.passed
    assert result.failure_category == "citation_validation"
    assert "quotation was not found" in (result.error or "")


def test_whitespace_normalized_quotation_matching_passes():
    payload = _valid_payload()
    payload["claims"][0]["quote"] = "The issuer creates tokens when users deposit cash."
    pages = [
        PageText(
            page=1,
            text=(
                "This paper studies a reserve-backed stablecoin system. "
                "The issuer creates tokens when users\ndeposit cash. "
                "A stablecoin issuer is the entity that creates tokens."
            ),
            char_count=len(
                "This paper studies a reserve-backed stablecoin system. "
                "The issuer creates tokens when users\ndeposit cash. "
                "A stablecoin issuer is the entity that creates tokens."
            ),
        ),
        _pages()[1],
    ]
    client = FakeOpenAIClient([json.dumps(payload)])

    result = extract_section(client, "model", _chunk(), pages, json_mode=True)

    assert result.passed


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
    payload = _valid_payload()
    payload["actors"][0].pop("role")
    payload["actors"][0]["page"] = "one"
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
    assert any(issue.expected_type == "integer" and issue.received_type == "string" for issue in result.schema_validation_issues)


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
    client = FakeOpenAIClient([json.dumps({"chunk_id": "chunk_001"}), json.dumps(_valid_payload())])

    result = extract_section(client, "model", _chunk(), _pages(), json_mode=True)

    assert result.passed
    assert [call["response_format"] for call in client.calls] == [
        {"type": "json_object"},
        {"type": "json_object"},
    ]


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

    monkeypatch.setattr(app, "run_doubleword_analysis", lambda **_kwargs: analysis_result)
    kimi_calls = 0

    def broken_synthesis(**_kwargs):
        nonlocal kimi_calls
        kimi_calls += 1
        raise RuntimeError("synthetic synthesis failure")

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
    assert session_state["analysis_status"] == "ready_for_synthesis"
    assert session_state["analysis_result"] is analysis_result
    assert session_state["section_map_results"] == analysis_result.map_results
    assert session_state["merged_analysis"] == analysis_result.merged

    app._ensure_session_defaults()

    assert session_state["analysis_result"] is analysis_result
    assert session_state["analysis_status"] == "ready_for_synthesis"


class FakeOpenAIClient:
    def __init__(self, responses, finish_reasons=None):
        self.responses = list(responses)
        self.finish_reasons = list(finish_reasons or [])
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        response = self.responses.pop(0)
        finish_reason = self.finish_reasons.pop(0) if self.finish_reasons else "stop"
        if isinstance(response, Exception):
            raise response
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=response), finish_reason=finish_reason)]
        )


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


def _chunk(chunk_id: str = "chunk_001") -> TextChunk:
    text = "[[page 1]]\n" + _pages()[0].text + "\n[[page 2]]\n" + _pages()[1].text
    return TextChunk(id=chunk_id, pages=[1, 2], text=text, char_count=len(text))


def _document():
    pages = _pages()
    return SimpleNamespace(filename="test.pdf", page_count=2, total_chars=sum(page.char_count for page in pages), pages=pages)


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
