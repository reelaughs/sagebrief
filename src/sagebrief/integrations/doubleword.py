from __future__ import annotations

import json
import multiprocessing
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Literal
from uuid import uuid4

import httpx
from openai import APIConnectionError, APITimeoutError, BadRequestError, OpenAI
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from ..chunking import chunk_page_text_map
from ..config import Settings
from ..evidence_registry import EvidencePassage, build_bounded_evidence_window, build_evidence_registry, registry_by_id
from ..models import PageText, SectionExtract, TextChunk
from ..schema_diagnostics import persist_schema_diagnostic
from ..section_validation import CitationGroundingDiagnostic, SectionExtractValidationError, validate_section_extract
from .aiand import ModelUnavailableError, ProviderConfigError


SECTION_EXTRACT_PROMPT_VERSION = "stablecoin_section_extract_v1"
SECTION_EXTRACT_MAX_TOKENS = 5000
TRANSPORT_RETRY_COUNT = 0
ATTEMPT_LOG_PATH = Path("logs") / "doubleword_attempts.jsonl"

SECTION_LIST_FIELDS = (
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
)

KEY_ALIASES = {
    "chunkId": "chunk_id",
    "documentProfile": "document_profile",
    "actorRelationships": "actor_relationships",
    "mechanismRelationships": "mechanism_relationships",
    "glossaryTerms": "glossary_terms",
    "actorType": "actor_type",
    "entityType": "entity_type",
    "claimType": "claim_type",
    "tradeOff": "trade_off",
    "whyUncertain": "why_uncertain",
    "structureSummary": "structure_summary",
    "documentType": "document_type",
    "evidenceIds": "evidence_ids",
    "extractionDisposition": "extraction_disposition",
    "noRelevantReason": "no_relevant_reason",
}

EXTRACTION_TASKS: tuple[tuple[str, str], ...] = (
    (
        "actors_roles",
        "Extract stablecoin actors and roles, including issuers, custodians, market makers, users, "
        "regulators, and other document-supported actors.",
    ),
    (
        "claims_evidence_metrics",
        "Extract central claims, evidence quotes, metrics, definitions, values, and methodology statements.",
    ),
    (
        "processes_mechanisms",
        "Extract processes and mechanisms such as reserve structure, minting, issuance, circulation, "
        "redemption, peg support, liquidity, and depeg paths.",
    ),
    (
        "assumptions_risks_uncertainties",
        "Extract explicit assumptions, inferred assumptions, uncertainties, risks, trade-offs, and mitigations.",
    ),
)


@dataclass(frozen=True)
class SchemaValidationIssue:
    path: str
    issue: str
    expected_type: str
    received_type: str


@dataclass(frozen=True)
class JsonStructureEntry:
    path: str
    json_type: str
    keys: tuple[str, ...] = ()


@dataclass(frozen=True)
class PageEvidenceCount:
    page: int
    count: int


@dataclass(frozen=True)
class ProviderItemCount:
    field: str
    count: int


@dataclass(frozen=True)
class TokenUsage:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


@dataclass(frozen=True)
class StructuralDiagnostic:
    failure_stage: Literal[
        "transport",
        "provider_deadline_exceeded",
        "json_parse",
        "schema",
        "citation",
        "semantic",
        "internal_application_error",
        "none",
    ]
    top_level_keys: tuple[str, ...] = ()
    normalized_top_level_keys: tuple[str, ...] = ()
    fields: tuple[JsonStructureEntry, ...] = ()
    normalized_fields: tuple[JsonStructureEntry, ...] = ()
    schema_issues: tuple[SchemaValidationIssue, ...] = ()
    finish_reason: str | None = None
    json_mode_requested: bool = True
    error: str | None = None
    citation_failures: tuple[CitationGroundingDiagnostic, ...] = ()
    evidence_registry_size_by_page: tuple[PageEvidenceCount, ...] = ()
    provider_item_counts: tuple[ProviderItemCount, ...] = ()
    token_usage: TokenUsage | None = None
    truncated: bool = False


@dataclass(frozen=True)
class ChatCompletionPayload:
    content: str
    finish_reason: str | None
    token_usage: TokenUsage | None = None
    provider_request_id: str | None = None


@dataclass(frozen=True)
class DoublewordTransportConfig:
    api_key: str
    base_url: str
    timeout_seconds: int


@dataclass(frozen=True)
class ProviderAttemptRecord:
    attempt_id: str
    document_hash: str
    chunk_id: str
    pages: tuple[int, ...]
    call_type: Literal["initial", "automatic_validation_retry", "corrective_abstention_retry"]
    started_at: str
    configured_deadline_seconds: int | None
    provider_name: str = "doubleword"
    model: str | None = None
    terminal_status: str = "started"
    completed_at: str | None = None
    elapsed_seconds: float | None = None
    sanitized_error_code: str | None = None
    provider_request_id: str | None = None
    extraction_contract_version: str = SECTION_EXTRACT_PROMPT_VERSION


class ProviderDeadlineExceeded(RuntimeError):
    pass


class ProviderTransportError(RuntimeError):
    pass


PROVIDER_MODEL_CONFIG = ConfigDict(extra="forbid")


class ProviderModel(BaseModel):
    model_config = PROVIDER_MODEL_CONFIG


class ProviderEvidenceMixin(ProviderModel):
    evidence_ids: list[str] = Field(min_length=1)

    @field_validator("evidence_ids")
    @classmethod
    def evidence_ids_are_unique(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("evidence_ids must be unique")
        return value


class ProviderDocumentProfile(ProviderEvidenceMixin):
    document_type: str = Field(min_length=2, max_length=80)
    purpose: str = Field(min_length=20, max_length=600)
    structure_summary: str = Field(min_length=10, max_length=800)


class ProviderActor(ProviderEvidenceMixin):
    name: str = Field(min_length=1, max_length=120)
    actor_type: str = Field(min_length=2, max_length=80)
    role: str = Field(min_length=10, max_length=400)


class ProviderResource(ProviderEvidenceMixin):
    name: str = Field(min_length=1, max_length=120)
    entity_type: str = Field(min_length=2, max_length=80)
    description: str = Field(min_length=5, max_length=400)


class ProviderClaim(ProviderEvidenceMixin):
    statement: str = Field(min_length=15, max_length=600)
    claim_type: str = Field(min_length=2, max_length=80)


class ProviderMechanism(ProviderEvidenceMixin):
    label: str = Field(min_length=2, max_length=120)
    relation: str = Field(
        min_length=2,
        max_length=80,
        description="Short relationship label, not explanatory prose.",
    )


class ProviderAssumption(ProviderEvidenceMixin):
    statement: str = Field(min_length=5, max_length=500)


class ProviderRisk(ProviderEvidenceMixin):
    title: str = Field(min_length=3, max_length=160)
    description: str = Field(min_length=5, max_length=500)
    trade_off: str | None = Field(default=None, min_length=5, max_length=500)


class ProviderMetric(ProviderEvidenceMixin):
    name: str = Field(min_length=2, max_length=160)
    definition: str = Field(min_length=5, max_length=500)
    value: str | None = Field(default=None, min_length=1, max_length=160)
    unit: str | None = Field(default=None, min_length=1, max_length=80)


class ProviderUncertainty(ProviderEvidenceMixin):
    issue: str = Field(min_length=3, max_length=240)
    why_uncertain: str = Field(min_length=5, max_length=500)


class ProviderGlossaryTerm(ProviderEvidenceMixin):
    term: str = Field(min_length=1, max_length=120)
    definition: str = Field(min_length=5, max_length=500)


class ProviderRelationship(ProviderEvidenceMixin):
    source: str = Field(min_length=1, max_length=160)
    target: str = Field(min_length=1, max_length=160)
    relationship: str = Field(min_length=2, max_length=160)


class ProviderEvidenceSelection(ProviderEvidenceMixin):
    pass


class ProviderSectionExtract(ProviderModel):
    chunk_id: str = Field(pattern=r"^chunk_[0-9]{3}$")
    pages: list[int] = Field(min_length=1)
    extraction_disposition: Literal["supported_content", "no_relevant_content"]
    no_relevant_reason: Literal["title_or_cover_page", "blank_or_non_text_page", "not_briefing_relevant"] | None = None
    document_profile: ProviderDocumentProfile | None = None
    actors: list[ProviderActor] = Field(default_factory=list)
    resources: list[ProviderResource] = Field(default_factory=list)
    actor_relationships: list[ProviderRelationship] = Field(default_factory=list)
    claims: list[ProviderClaim] = Field(default_factory=list)
    mechanisms: list[ProviderMechanism] = Field(default_factory=list)
    mechanism_relationships: list[ProviderRelationship] = Field(default_factory=list)
    evidence: list[ProviderEvidenceSelection] = Field(default_factory=list)
    assumptions: list[ProviderAssumption] = Field(default_factory=list)
    risks: list[ProviderRisk] = Field(default_factory=list)
    metrics: list[ProviderMetric] = Field(default_factory=list)
    uncertainties: list[ProviderUncertainty] = Field(default_factory=list)
    glossary_terms: list[ProviderGlossaryTerm] = Field(default_factory=list)

    @model_validator(mode="after")
    def disposition_matches_items(self) -> "ProviderSectionExtract":
        supported_item_count = _provider_supported_item_count(self)
        if self.extraction_disposition == "supported_content":
            if self.no_relevant_reason is not None:
                raise ValueError("supported_content_with_no_relevant_reason")
            if supported_item_count == 0:
                raise ValueError("supported_content_with_no_semantic_items")
        else:
            if self.no_relevant_reason is None:
                raise ValueError("no_relevant_content_missing_reason")
        return self


class ProviderEvidenceResolutionError(ValueError):
    pass


def _provider_supported_item_count(provider: ProviderSectionExtract) -> int:
    total = 1 if provider.document_profile is not None else 0
    for field_name in SECTION_LIST_FIELDS:
        total += len(getattr(provider, field_name))
    return total


@dataclass(frozen=True)
class ExtractionJobResult:
    chunk_id: str
    extract: SectionExtract | None
    error: str | None = None
    initial_call_count: int = 1
    corrective_abstention_retry_count: int = 0
    automatic_retry_count: int = 0
    user_retry_count: int = 0
    response_schema_validation_passed: bool = False
    citation_validation_passed: bool = False
    failure_category: str | None = None
    schema_validation_issues: tuple[SchemaValidationIssue, ...] = ()
    structural_diagnostic: StructuralDiagnostic | None = None
    citation_failures: tuple[CitationGroundingDiagnostic, ...] = ()
    task: str = "section_extract"
    attempt_records: tuple[ProviderAttemptRecord, ...] = ()

    @property
    def passed(self) -> bool:
        return (
            self.extract is not None
            and self.error is None
            and self.response_schema_validation_passed
            and self.citation_validation_passed
        )

    @property
    def retry_count(self) -> int:
        return self.automatic_retry_count + self.corrective_abstention_retry_count + self.user_retry_count


def response_schema_status(result: object) -> Literal["passed", "failed", "not run"]:
    if bool(getattr(result, "response_schema_validation_passed", False)):
        return "passed"
    category = getattr(result, "failure_category", None)
    if category in {
        "internal_application_error",
        "transport",
        "provider_deadline_exceeded",
        "truncated_completion",
        "json_parse",
    }:
        return "not run"
    return "failed"


def citation_validation_status(result: object) -> Literal["passed", "failed", "not run"]:
    if bool(getattr(result, "citation_validation_passed", False)):
        return "passed"
    category = getattr(result, "failure_category", None)
    if category in {
        "internal_application_error",
        "transport",
        "provider_deadline_exceeded",
        "truncated_completion",
        "json_parse",
        "response_schema",
    }:
        return "not run"
    return "failed"


def list_doubleword_models(settings: Settings) -> list[str]:
    if not settings.doubleword_api_key:
        raise ProviderConfigError("DOUBLEWORD_API_KEY is required for model preflight.")
    if not settings.doubleword_base_url:
        raise ProviderConfigError("DOUBLEWORD_BASE_URL is required for model preflight.")

    url = settings.doubleword_base_url.rstrip("/") + "/models"
    headers = {"Authorization": f"Bearer {settings.doubleword_api_key}"}
    with httpx.Client(timeout=settings.request_timeout_seconds) as client:
        response = client.get(url, headers=headers)
        response.raise_for_status()
    data = response.json()
    return sorted(item["id"] for item in data.get("data", []) if "id" in item)


def list_doubleword_models_openai(settings: Settings) -> list[str]:
    client = doubleword_client_from_env(settings)
    return sorted(model.id for model in client.models.list().data if getattr(model, "id", None))


def doubleword_client_from_env(settings: Settings) -> OpenAI:
    if not settings.doubleword_api_key:
        raise ProviderConfigError("DOUBLEWORD_API_KEY is required.")
    if not settings.doubleword_base_url:
        raise ProviderConfigError("DOUBLEWORD_BASE_URL is required.")
    return OpenAI(
        api_key=settings.doubleword_api_key,
        base_url=settings.doubleword_base_url,
        timeout=_httpx_timeout(settings.request_timeout_seconds),
        max_retries=0,
    )


def doubleword_transport_config_from_env(settings: Settings) -> DoublewordTransportConfig:
    if not settings.doubleword_api_key:
        raise ProviderConfigError("DOUBLEWORD_API_KEY is required.")
    if not settings.doubleword_base_url:
        raise ProviderConfigError("DOUBLEWORD_BASE_URL is required.")
    return DoublewordTransportConfig(
        api_key=settings.doubleword_api_key,
        base_url=settings.doubleword_base_url,
        timeout_seconds=settings.request_timeout_seconds,
    )


def _httpx_timeout(seconds: int) -> httpx.Timeout:
    bounded = max(1, int(seconds))
    return httpx.Timeout(timeout=bounded, connect=min(10, bounded), read=bounded, write=bounded, pool=min(10, bounded))


def confirm_doubleword_model(settings: Settings) -> tuple[bool, list[str], str | None]:
    try:
        model_ids = list_doubleword_models_openai(settings)
    except Exception as exc:
        return False, [], str(exc)
    if settings.doubleword_model not in model_ids:
        raise ModelUnavailableError(
            f"Configured Doubleword model is unavailable. Available model IDs: {', '.join(model_ids)}"
        )
    return True, model_ids, None


def smoke_doubleword_json_mode(settings: Settings) -> bool:
    client = doubleword_client_from_env(settings)
    payload = _chat_completion_content(
        client=client,
        model=settings.doubleword_model,
        messages=[
            {"role": "system", "content": "Return JSON only."},
            {"role": "user", "content": 'Return exactly {"ok": true}.'},
        ],
        response_format={"type": "json_object"},
        max_tokens=16,
        deadline_seconds=settings.request_timeout_seconds,
        transport_config=doubleword_transport_config_from_env(settings),
    )
    return bool(json.loads(payload.content).get("ok"))


def smoke_doubleword_strict_json_prompt(settings: Settings) -> bool:
    client = doubleword_client_from_env(settings)
    payload = _chat_completion_content(
        client=client,
        model=settings.doubleword_model,
        messages=[
            {"role": "system", "content": "Return only a JSON object. Do not include prose."},
            {"role": "user", "content": 'Return exactly {"ok": true}.'},
        ],
        response_format=None,
        max_tokens=16,
        deadline_seconds=settings.request_timeout_seconds,
        transport_config=doubleword_transport_config_from_env(settings),
    )
    return bool(json.loads(payload.content).get("ok"))


def map_sections_through_doubleword(
    chunks: list[TextChunk],
    pages: list[PageText],
    settings: Settings,
    *,
    document_hash: str = "",
    json_mode: bool,
    max_attempts: int = 2,
    stop_on_first_failure: bool = False,
    allow_abstention_retry: bool = False,
    retry_chunk_ids: set[str] | None = None,
    progress_callback: Callable[[int, int, str, str], None] | None = None,
) -> list[ExtractionJobResult]:
    client = doubleword_client_from_env(settings)
    transport_config = doubleword_transport_config_from_env(settings) if isinstance(client, OpenAI) else None
    max_workers = max(1, min(settings.max_parallel_extractions, 4))
    selected_chunks = [chunk for chunk in chunks if retry_chunk_ids is None or chunk.id in retry_chunk_ids]
    selected_by_id = {chunk.id: chunk for chunk in selected_chunks}
    results: list[ExtractionJobResult] = []
    completed = 0

    if stop_on_first_failure:
        for index, chunk in enumerate(selected_chunks, start=1):
            _emit_progress(progress_callback, index, len(selected_chunks), chunk.id, "starting")
            _emit_progress(progress_callback, index, len(selected_chunks), chunk.id, "waiting")
            try:
                result = extract_section(
                    client,
                    settings.doubleword_model,
                    chunk,
                    pages,
                    json_mode=json_mode,
                    max_attempts=max_attempts,
                    allow_abstention_retry=allow_abstention_retry,
                    deadline_seconds=settings.request_timeout_seconds,
                    transport_config=transport_config,
                    document_hash=document_hash,
                )
            except ProviderDeadlineExceeded as exc:
                result = _transport_failure_result(
                    chunk=chunk,
                    category="provider_deadline_exceeded",
                    stage="provider_deadline_exceeded",
                    error=sanitize_provider_error(exc),
                    json_mode=json_mode,
                )
            except (ProviderTransportError, APIConnectionError, APITimeoutError, httpx.TransportError) as exc:
                result = ExtractionJobResult(
                    chunk_id=chunk.id,
                    extract=None,
                    error=sanitize_provider_error(exc),
                    failure_category="transport",
                    structural_diagnostic=StructuralDiagnostic(
                        failure_stage="transport",
                        json_mode_requested=json_mode,
                        error=sanitize_provider_error(exc),
                    ),
                )
            except Exception as exc:
                result = ExtractionJobResult(
                    chunk_id=chunk.id,
                    extract=None,
                    error="internal application error: " + sanitize_provider_error(exc),
                    failure_category="internal_application_error",
                    structural_diagnostic=StructuralDiagnostic(
                        failure_stage="internal_application_error",
                        json_mode_requested=json_mode,
                        error=sanitize_provider_error(exc),
                    ),
                )
            results.append(result)
            completed += 1
            _emit_progress(
                progress_callback,
                completed,
                len(selected_chunks),
                chunk.id,
                "passed" if result.passed else "failed",
            )
            if not result.passed:
                break
        return results

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                extract_section,
                client,
                settings.doubleword_model,
                chunk,
                pages,
                json_mode=json_mode,
                max_attempts=max_attempts,
                allow_abstention_retry=allow_abstention_retry,
                deadline_seconds=settings.request_timeout_seconds,
                transport_config=transport_config,
                document_hash=document_hash,
            ): chunk.id
            for chunk in selected_chunks
        }
        for future in as_completed(futures):
            chunk_id = futures[future]
            completed += 1
            try:
                result = future.result()
                results.append(result)
                _emit_progress(
                    progress_callback,
                    completed,
                    len(selected_chunks),
                    chunk_id,
                    "passed" if result.passed else "failed",
                )
            except ProviderDeadlineExceeded as exc:
                results.append(
                    _transport_failure_result(
                        chunk=selected_by_id[chunk_id],
                        category="provider_deadline_exceeded",
                        stage="provider_deadline_exceeded",
                        error=sanitize_provider_error(exc),
                        json_mode=json_mode,
                    )
                )
                _emit_progress(progress_callback, completed, len(selected_chunks), chunk_id, "failed")
            except (ProviderTransportError, APIConnectionError, APITimeoutError, httpx.TransportError) as exc:
                results.append(
                    ExtractionJobResult(
                        chunk_id=chunk_id,
                        extract=None,
                        error=sanitize_provider_error(exc),
                        failure_category="transport",
                        structural_diagnostic=StructuralDiagnostic(
                            failure_stage="transport",
                            json_mode_requested=json_mode,
                            error=sanitize_provider_error(exc),
                        ),
                    )
                )
                _emit_progress(progress_callback, completed, len(selected_chunks), chunk_id, "failed")
            except Exception as exc:
                results.append(
                    ExtractionJobResult(
                        chunk_id=chunk_id,
                        extract=None,
                        error="internal application error: " + sanitize_provider_error(exc),
                        failure_category="internal_application_error",
                        structural_diagnostic=StructuralDiagnostic(
                            failure_stage="internal_application_error",
                            json_mode_requested=json_mode,
                            error=sanitize_provider_error(exc),
                        ),
                    )
                )
                _emit_progress(progress_callback, completed, len(selected_chunks), chunk_id, "failed")
    chunk_order = {chunk.id: index for index, chunk in enumerate(chunks)}
    return sorted(results, key=lambda result: chunk_order.get(result.chunk_id, 999_999))


def extract_section(
    client: OpenAI,
    model: str,
    chunk: TextChunk,
    pages: list[PageText],
    *,
    json_mode: bool,
    max_attempts: int = 2,
    allow_abstention_retry: bool = False,
    deadline_seconds: int | None = None,
    transport_config: DoublewordTransportConfig | None = None,
    document_hash: str = "",
    provider_name: str = "doubleword",
    completion_max_tokens: int = SECTION_EXTRACT_MAX_TOKENS,
    completion_token_parameter: Literal["max_tokens", "max_completion_tokens"] = "max_tokens",
) -> ExtractionJobResult:
    evidence_registry = build_bounded_evidence_window(build_evidence_registry(chunk))
    messages = build_section_extract_messages(
        chunk,
        evidence_registry=evidence_registry,
        strict_json_only=not json_mode,
    )
    result = _extract_section_attempts(
        client,
        model,
        chunk,
        pages,
        json_mode=json_mode,
        max_attempts=max_attempts,
        evidence_registry=evidence_registry,
        messages=messages,
        deadline_seconds=deadline_seconds,
        transport_config=transport_config,
        document_hash=document_hash,
        call_type="initial",
        provider_name=provider_name,
        completion_max_tokens=completion_max_tokens,
        completion_token_parameter=completion_token_parameter,
    )
    if allow_abstention_retry and should_retry_suspicious_abstention(result, chunk, evidence_registry):
        corrective_messages = build_section_extract_messages(
            chunk,
            evidence_registry=evidence_registry,
            strict_json_only=not json_mode,
            corrective_abstention_retry=True,
        )
        corrective = _extract_section_attempts(
            client,
            model,
            chunk,
            pages,
            json_mode=json_mode,
            max_attempts=1,
            evidence_registry=evidence_registry,
            messages=corrective_messages,
            deadline_seconds=deadline_seconds,
            transport_config=transport_config,
            document_hash=document_hash,
            call_type="corrective_abstention_retry",
            provider_name=provider_name,
            completion_max_tokens=completion_max_tokens,
            completion_token_parameter=completion_token_parameter,
        )
        if corrective.passed:
            return replace(
                corrective,
                initial_call_count=result.initial_call_count,
                corrective_abstention_retry_count=1,
                attempt_records=(*result.attempt_records, *corrective.attempt_records),
            )
        if should_retry_suspicious_abstention(corrective, chunk, evidence_registry):
            return replace(
                corrective,
                error="persistent suspicious empty extraction",
                failure_category="persistent_suspicious_empty_extraction",
                initial_call_count=result.initial_call_count,
                corrective_abstention_retry_count=1,
                attempt_records=(*result.attempt_records, *corrective.attempt_records),
            )
        return replace(
            corrective,
            initial_call_count=result.initial_call_count,
            corrective_abstention_retry_count=1,
            attempt_records=(*result.attempt_records, *corrective.attempt_records),
        )
    return result


def _extract_section_attempts(
    client: OpenAI,
    model: str,
    chunk: TextChunk,
    pages: list[PageText],
    *,
    json_mode: bool,
    max_attempts: int,
    evidence_registry: list[EvidencePassage],
    messages: list[dict[str, str]],
    deadline_seconds: int | None,
    transport_config: DoublewordTransportConfig | None,
    document_hash: str,
    call_type: Literal["initial", "corrective_abstention_retry"],
    provider_name: str,
    completion_max_tokens: int,
    completion_token_parameter: Literal["max_tokens", "max_completion_tokens"],
) -> ExtractionJobResult:

    attempt_records: list[ProviderAttemptRecord] = []
    for attempt in range(max(1, max_attempts)):
        attempt_record = _start_attempt_record(
            document_hash=document_hash,
            chunk=chunk,
            call_type=call_type if attempt == 0 else "automatic_validation_retry",
            deadline_seconds=deadline_seconds,
            provider_name=provider_name,
            model=model,
        )
        _write_attempt_event(attempt_record)
        raw_data: dict[str, Any] | None = None
        data: dict[str, Any] | None = None
        completion: ChatCompletionPayload | None = None
        try:
            completion = _chat_completion_content(
                client=client,
                model=model,
                messages=messages,
                response_format={"type": "json_object"} if json_mode else None,
                max_tokens=completion_max_tokens,
                token_parameter=completion_token_parameter,
                deadline_seconds=deadline_seconds,
                transport_config=transport_config,
            )
            attempt_record = _complete_attempt_record(
                attempt_record,
                terminal_status="completed",
                provider_request_id=completion.provider_request_id,
            )
            _write_attempt_event(attempt_record)
            attempt_records.append(attempt_record)
            if completion.finish_reason == "length":
                diagnostic = StructuralDiagnostic(
                    failure_stage="transport",
                    finish_reason=completion.finish_reason,
                    json_mode_requested=json_mode,
                    error="completion truncated before JSON parsing",
                    evidence_registry_size_by_page=evidence_registry_counts(evidence_registry),
                    token_usage=completion.token_usage,
                    truncated=True,
                )
                return ExtractionJobResult(
                    chunk_id=chunk.id,
                    extract=None,
                    error="completion truncated before JSON parsing",
                    automatic_retry_count=attempt,
                    failure_category="truncated_completion",
                    structural_diagnostic=diagnostic,
                    attempt_records=tuple(attempt_records),
                )
            raw_data = parse_provider_json_object(completion.content)
            data = adapt_provider_section_payload(raw_data, evidence_registry=evidence_registry, chunk=chunk)
            diagnostic = structural_diagnostic(
                raw_data=raw_data,
                normalized_data=data,
                failure_stage="none",
                finish_reason=completion.finish_reason,
                json_mode_requested=json_mode,
                evidence_registry=evidence_registry,
                token_usage=completion.token_usage,
            )
            extract = SectionExtract.model_validate(data)
            validate_section_extract(extract, chunk=chunk, pages=pages)
            if is_suspicious_empty_extraction(chunk, evidence_registry, extract):
                suspicious_diagnostic = structural_diagnostic(
                    raw_data=raw_data,
                    normalized_data=data,
                    failure_stage="semantic",
                    finish_reason=completion.finish_reason,
                    json_mode_requested=json_mode,
                    evidence_registry=evidence_registry,
                    token_usage=completion.token_usage,
                    error="content-bearing chunk returned no supported semantic items",
                )
                return ExtractionJobResult(
                    chunk_id=chunk.id,
                    extract=extract,
                    error="suspicious empty extraction",
                    automatic_retry_count=attempt,
                    response_schema_validation_passed=True,
                    citation_validation_passed=True,
                    failure_category="suspicious_empty_extraction",
                    structural_diagnostic=suspicious_diagnostic,
                    attempt_records=tuple(attempt_records),
                )
            return ExtractionJobResult(
                chunk_id=chunk.id,
                extract=extract,
                automatic_retry_count=attempt,
                response_schema_validation_passed=True,
                citation_validation_passed=True,
                structural_diagnostic=diagnostic,
                attempt_records=tuple(attempt_records),
            )
        except ProviderDeadlineExceeded as exc:
            failed_record = _complete_attempt_record(
                attempt_record,
                terminal_status="deadline_exceeded",
                sanitized_error_code="provider_deadline_exceeded",
            )
            _write_attempt_event(failed_record)
            attempt_records.append(failed_record)
            return ExtractionJobResult(
                chunk_id=chunk.id,
                extract=None,
                error=sanitize_provider_error(exc),
                initial_call_count=1,
                automatic_retry_count=attempt,
                failure_category="provider_deadline_exceeded",
                structural_diagnostic=StructuralDiagnostic(
                    failure_stage="provider_deadline_exceeded",
                    json_mode_requested=json_mode,
                    error=sanitize_provider_error(exc),
                    evidence_registry_size_by_page=evidence_registry_counts(evidence_registry),
                ),
                attempt_records=tuple(attempt_records),
            )
        except (ProviderTransportError, APIConnectionError, APITimeoutError, httpx.TransportError) as exc:
            failed_record = _complete_attempt_record(
                attempt_record,
                terminal_status="transport_failed",
                sanitized_error_code=type(exc).__name__,
            )
            _write_attempt_event(failed_record)
            attempt_records.append(failed_record)
            return ExtractionJobResult(
                chunk_id=chunk.id,
                extract=None,
                error=sanitize_provider_error(exc),
                initial_call_count=1,
                automatic_retry_count=attempt,
                failure_category="transport",
                structural_diagnostic=StructuralDiagnostic(
                    failure_stage="transport",
                    json_mode_requested=json_mode,
                    error=sanitize_provider_error(exc),
                    evidence_registry_size_by_page=evidence_registry_counts(evidence_registry),
                ),
                attempt_records=tuple(attempt_records),
            )
        except json.JSONDecodeError as exc:
            diagnostic = StructuralDiagnostic(
                failure_stage="json_parse",
                json_mode_requested=json_mode,
                error=_json_error_summary(exc),
            )
            if attempt < max_attempts - 1:
                messages = _retry_messages(messages, "The previous response was not valid JSON.")
                continue
            return ExtractionJobResult(
                chunk_id=chunk.id,
                extract=None,
                error="malformed JSON",
                automatic_retry_count=attempt,
                failure_category="json_parse",
                structural_diagnostic=diagnostic,
                attempt_records=tuple(attempt_records),
            )
        except ValidationError as exc:
            persist_schema_diagnostic(
                attempt=attempt_record,
                finish_reason=completion.finish_reason if completion is not None else None,
                raw_data=raw_data or {},
                normalized_keys=sorted({KEY_ALIASES.get(key, key) for key in (raw_data or {})}
                                       | set(SECTION_LIST_FIELDS) | {"document_profile"}),
                schema=(SectionExtract if data is not None else ProviderSectionExtract).model_json_schema(),
                registry=evidence_registry,
                error=exc,
            )
            schema_issues = _schema_validation_issues(exc)
            diagnostic = structural_diagnostic(
                raw_data=raw_data,
                normalized_data=data,
                failure_stage="schema",
                finish_reason=completion.finish_reason if completion is not None else None,
                json_mode_requested=json_mode,
                schema_issues=schema_issues,
                evidence_registry=evidence_registry,
                token_usage=completion.token_usage if completion is not None else None,
                error="response schema validation failed",
            )
            if attempt < max_attempts - 1:
                messages = _retry_messages(messages, "The previous response failed the SectionExtract schema.")
                continue
            return ExtractionJobResult(
                chunk_id=chunk.id,
                extract=None,
                error="response schema validation failed",
                automatic_retry_count=attempt,
                response_schema_validation_passed=False,
                citation_validation_passed=False,
                failure_category="response_schema",
                schema_validation_issues=schema_issues,
                structural_diagnostic=diagnostic,
                attempt_records=tuple(attempt_records),
            )
        except ProviderEvidenceResolutionError as exc:
            persist_schema_diagnostic(
                attempt=attempt_record,
                finish_reason=completion.finish_reason if completion is not None else None,
                raw_data=raw_data or {},
                normalized_keys=sorted({KEY_ALIASES.get(key, key) for key in (raw_data or {})}
                                       | set(SECTION_LIST_FIELDS) | {"document_profile"}),
                schema=ProviderSectionExtract.model_json_schema(),
                registry=evidence_registry,
            )
            diagnostic = structural_diagnostic(
                raw_data=raw_data,
                normalized_data=data,
                failure_stage="schema",
                finish_reason=completion.finish_reason if completion is not None else None,
                json_mode_requested=json_mode,
                evidence_registry=evidence_registry,
                token_usage=completion.token_usage if completion is not None else None,
                error=sanitize_provider_error(exc),
            )
            if attempt < max_attempts - 1:
                messages = _retry_messages(
                    messages,
                    "The previous response referenced an invalid evidence_id. Select only supplied evidence_ids.",
                )
                continue
            return ExtractionJobResult(
                chunk_id=chunk.id,
                extract=None,
                error=sanitize_provider_error(exc),
                automatic_retry_count=attempt,
                response_schema_validation_passed=False,
                citation_validation_passed=False,
                failure_category="response_schema",
                structural_diagnostic=diagnostic,
                attempt_records=tuple(attempt_records),
            )
        except SectionExtractValidationError as exc:
            diagnostic = structural_diagnostic(
                raw_data=raw_data,
                normalized_data=data,
                failure_stage="citation",
                finish_reason=completion.finish_reason if completion is not None else None,
                json_mode_requested=json_mode,
                evidence_registry=evidence_registry,
                token_usage=completion.token_usage if completion is not None else None,
                error="citation validation failed",
                citation_failures=exc.failures,
            )
            if attempt < max_attempts - 1:
                messages = _retry_messages(
                    messages,
                    "The previous response failed citation validation. Copy only exact contiguous quotations "
                    "from the cited chunk pages; do not paraphrase, use ellipses, or join non-contiguous spans.",
                )
                continue
            return ExtractionJobResult(
                chunk_id=chunk.id,
                extract=None,
                error=str(exc),
                automatic_retry_count=attempt,
                response_schema_validation_passed=True,
                citation_validation_passed=False,
                failure_category="citation_validation",
                structural_diagnostic=diagnostic,
                citation_failures=exc.failures,
                attempt_records=tuple(attempt_records),
            )
        except BadRequestError:
            failed_record = _complete_attempt_record(
                attempt_record,
                terminal_status="provider_rejected_request",
                sanitized_error_code="BadRequestError",
            )
            _write_attempt_event(failed_record)
            attempt_records.append(failed_record)
            return ExtractionJobResult(
                chunk_id=chunk.id,
                extract=None,
                error="provider rejected request",
                automatic_retry_count=attempt,
                failure_category="transport",
                structural_diagnostic=StructuralDiagnostic(
                    failure_stage="transport",
                    json_mode_requested=json_mode,
                    error="provider rejected request",
                    evidence_registry_size_by_page=evidence_registry_counts(evidence_registry),
                ),
                attempt_records=tuple(attempt_records),
            )

    raise ValueError("unreachable extraction retry state")


def build_section_extract_messages(
    chunk: TextChunk,
    *,
    evidence_registry: list[EvidencePassage] | None = None,
    strict_json_only: bool,
    corrective_abstention_retry: bool = False,
) -> list[dict[str, str]]:
    validate_request_chunk_context(chunk)
    evidence_registry = evidence_registry or build_evidence_registry(chunk)
    json_mode_line = "Return a JSON object only." if strict_json_only else "Use JSON mode and return one object."
    evidence_counts = evidence_registry_counts(evidence_registry)
    evidence_summary = ", ".join(f"page {item.page}: {item.count}" for item in evidence_counts) or "none"
    substantive_note = ""
    if {2, 3}.issubset(set(chunk.pages)) and any(item.page in {2, 3} and item.count for item in evidence_counts):
        substantive_note = (
            "Pages 2-3 contain substantive source material. Do not treat a title page within a multi-page "
            "chunk as making the whole chunk non-substantive.\n"
        )
    corrective_note = ""
    if corrective_abstention_retry:
        corrective_note = (
            "Corrective abstention retry: the supplied page has already been classified by the application "
            "as content-bearing. The prior attempt returned no supported semantic items. Inspect the supplied "
            "evidence registry again. Return directly supported actors, resources, relationships, claims, "
            "mechanisms, assumptions, risks, metrics, uncertainties, glossary terms, or evidence using only "
            "supplied evidence_ids. Omit unsupported individual items. Use no_relevant_content only if there "
            "is genuinely no briefing-relevant evidence in the supplied registry.\n\n"
        )
    return [
        {
            "role": "system",
            "content": (
                "You are SageBrief's stablecoin section extractor. Extract only from the supplied text. "
                "Do not use outside knowledge. Omit anything unsupported by the supplied text. "
                "Do not generate discussion questions. Preserve exact page-marker grounding. "
                "Every important item must cite one or more supplied evidence_ids. Never generate quotation "
                "text. Never generate page numbers. Never invent an evidence_id. Select the smallest passage "
                "that directly supports the item. Omit unsupported items. Do not combine non-contiguous "
                "evidence into one citation; cite multiple evidence_ids when multiple contiguous passages "
                "are needed. "
                "Use not_stated instead of guessing when a requested detail is absent. "
                "For mechanisms[].relation, return a short relationship label of a few words, not an "
                "explanatory sentence or paragraph. "
                "Set extraction_disposition to supported_content when any briefing-relevant stablecoin "
                "content is present. Set extraction_disposition to no_relevant_content only when the supplied "
                "evidence contains no briefing-relevant material, and then choose no_relevant_reason from "
                "title_or_cover_page, blank_or_non_text_page, or not_briefing_relevant. Omit an individual "
                "unsupported item, not the entire extraction. "
                "Keep the JSON compact: prefer the most important supported items and return no more than "
                "eight items in any one array. "
                f"{json_mode_line}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"Prompt version: {SECTION_EXTRACT_PROMPT_VERSION}\n"
                f"Chunk ID: {chunk.id}\n"
                f"Chunk pages: {chunk.pages!r}\n"
                f"Evidence passage counts by page: {evidence_summary}\n"
                f"{substantive_note}\n"
                f"{corrective_note}"
                "Extract document profile, actors and roles, actor/resource relationships, claims, "
                "mechanism steps and directed relationships, assumptions, evidence, risks and trade-offs, "
                "metrics and definitions, uncertainties, glossary terms, and supporting evidence IDs.\n\n"
                "Return an object matching this shape exactly. extraction_disposition is required. "
                "If extraction_disposition is supported_content, return at least one directly supported "
                "semantic item. Arrays may be empty, but any candidate item "
                "must include evidence_ids selected from the supplied registry. Do not include page or quote "
                "fields in semantic items. Do not invent IDs. Do not include unsupported items. "
                "Do not include fields that are not shown in these examples. Candidate object examples: "
                'actors [{"name":"","actor_type":"","role":"","evidence_ids":["evidence_chunk_001_0001"]}], '
                'resources [{"name":"","entity_type":"","description":"","evidence_ids":["evidence_chunk_001_0001"]}], '
                'actor_relationships [{"source":"","target":"","relationship":"","evidence_ids":["evidence_chunk_001_0001"]}], '
                'claims [{"statement":"","claim_type":"","evidence_ids":["evidence_chunk_001_0001"]}], '
                'mechanisms [{"label":"","relation":"short relationship label","evidence_ids":["evidence_chunk_001_0001"]}], '
                'mechanism_relationships [{"source":"","target":"","relationship":"","evidence_ids":["evidence_chunk_001_0001"]}], '
                'evidence [{"evidence_ids":["evidence_chunk_001_0001"]}], '
                'assumptions [{"statement":"","evidence_ids":["evidence_chunk_001_0001"]}], '
                'risks [{"title":"","description":"","trade_off":null,"evidence_ids":["evidence_chunk_001_0001"]}], '
                'metrics [{"name":"","definition":"","value":null,"unit":null,"evidence_ids":["evidence_chunk_001_0001"]}], '
                'uncertainties [{"issue":"","why_uncertain":"","evidence_ids":["evidence_chunk_001_0001"]}], '
                'glossary_terms [{"term":"","definition":"","evidence_ids":["evidence_chunk_001_0001"]}]. '
                "Every metrics[*].value must be a JSON string or null. Quote numeric values: "
                'use "value":"100", never "value":100; use "value":null when no value is stated. '
                "Include document_profile when the chunk supports document purpose, document type, and "
                "structure; otherwise set it to null. When document_profile is an object, "
                "structure_summary is required: a string of 10-800 characters. Use exactly these fields:\n"
                'document_profile {"document_type":"","purpose":"","structure_summary":"",'
                '"evidence_ids":["evidence_chunk_001_0001"]}.\n'
                "Top-level object example:\n"
                "{"
                '"chunk_id":"chunk_001","pages":[1],'
                '"extraction_disposition":"no_relevant_content","no_relevant_reason":"title_or_cover_page",'
                '"document_profile":null,'
                '"actors":[],"resources":[],"actor_relationships":[],"claims":[],"mechanisms":[],'
                '"mechanism_relationships":[],"evidence":[],"assumptions":[],'
                '"risks":[],"metrics":[],"uncertainties":[],"glossary_terms":[]'
                "}\n\n"
                f"Use chunk_id {chunk.id!r} and pages {chunk.pages!r}.\n\n"
                "Evidence registry for this chunk. Select only these IDs; each text value is an exact "
                "contiguous passage from the cited PDF page:\n"
                + json.dumps(
                    [
                        {
                            "evidence_id": passage.evidence_id,
                            "page": passage.page,
                            "text": passage.text,
                        }
                        for passage in evidence_registry
                    ],
                    ensure_ascii=False,
                )
            ),
        },
    ]


def validate_request_chunk_context(chunk: TextChunk) -> None:
    page_map = chunk_page_text_map(chunk)
    missing_pages = [page for page in chunk.pages if page not in page_map]
    unexpected_pages = [page for page in page_map if page not in set(chunk.pages)]
    if missing_pages or unexpected_pages:
        raise ValueError("chunk page markers do not match chunk page list")
    if len(chunk.text) != chunk.char_count:
        raise ValueError("chunk char_count does not match request text length")
    for page, text in page_map.items():
        if not text.strip():
            raise ValueError(f"chunk page {page} has no text after page marker")


def sanitize_provider_error(exc: Exception) -> str:
    text = f"{type(exc).__name__}: {exc}"
    text = text.replace("\n", " ")
    if len(text) > 300:
        text = text[:297] + "..."
    return text


def with_user_retry_count(result: ExtractionJobResult, user_retry_count: int) -> ExtractionJobResult:
    return replace(result, user_retry_count=user_retry_count)


def parse_provider_json_object(payload: str) -> dict[str, Any]:
    text = _strip_markdown_json_fence(payload)
    decoder = json.JSONDecoder()
    start = text.find("{")
    if start == -1:
        raise json.JSONDecodeError("no JSON object found", text, 0)
    data, end = decoder.raw_decode(text[start:])
    trailing = text[start + end :].strip()
    if trailing:
        raise json.JSONDecodeError("extra content after JSON object", text, start + end)
    if not isinstance(data, dict):
        raise json.JSONDecodeError("top-level JSON value is not an object", text, start)
    return data


def adapt_provider_section_payload(
    payload: dict[str, Any],
    *,
    evidence_registry: list[EvidencePassage] | None = None,
    chunk: TextChunk | None = None,
) -> dict[str, Any]:
    normalized = _normalize_key_aliases(payload)
    for field_name in SECTION_LIST_FIELDS:
        normalized.setdefault(field_name, [])
    normalized.setdefault("document_profile", None)
    if evidence_registry is not None:
        return _resolve_provider_evidence_ids(normalized, evidence_registry=evidence_registry, chunk=chunk)
    _separate_resource_like_actors(normalized)
    return normalized


def _resolve_provider_evidence_ids(
    payload: dict[str, Any],
    *,
    evidence_registry: list[EvidencePassage],
    chunk: TextChunk | None,
) -> dict[str, Any]:
    provider = ProviderSectionExtract.model_validate(payload)
    if (
        provider.extraction_disposition == "no_relevant_content"
        and chunk is not None
        and chunk_has_substantive_text(chunk, evidence_registry)
    ):
        raise ProviderEvidenceResolutionError("no_relevant_content_on_content_bearing_chunk")
    evidence_lookup = registry_by_id(evidence_registry)
    chunk_pages = set(chunk.pages if chunk is not None else provider.pages)

    def resolve_many(evidence_ids: list[str]) -> list[EvidencePassage]:
        passages: list[EvidencePassage] = []
        for evidence_id in evidence_ids:
            passage = evidence_lookup.get(evidence_id)
            if passage is None:
                raise ProviderEvidenceResolutionError(f"unknown evidence_id: {evidence_id}")
            if passage.page not in chunk_pages:
                raise ProviderEvidenceResolutionError(f"evidence_id outside active chunk: {evidence_id}")
            passages.append(passage)
        return passages

    def expand_item(item: ProviderEvidenceMixin, semantic: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            {
                **semantic,
                "page": passage.page,
                "quote": passage.text,
            }
            for passage in resolve_many(item.evidence_ids)
        ]

    canonical: dict[str, Any] = {
        "chunk_id": provider.chunk_id,
        "pages": provider.pages,
        "document_profile": None,
    }
    if provider.document_profile is not None:
        passage = resolve_many(provider.document_profile.evidence_ids)[0]
        canonical["document_profile"] = {
            "document_type": provider.document_profile.document_type,
            "purpose": provider.document_profile.purpose,
            "structure_summary": provider.document_profile.structure_summary,
            "page": passage.page,
            "quote": passage.text,
        }

    canonical["actors"] = [
        resolved
        for item in provider.actors
        for resolved in expand_item(
            item,
            {"name": item.name, "actor_type": item.actor_type, "role": item.role},
        )
    ]
    canonical["resources"] = [
        resolved
        for item in provider.resources
        for resolved in expand_item(
            item,
            {"name": item.name, "entity_type": item.entity_type, "description": item.description},
        )
    ]
    canonical["actor_relationships"] = [
        resolved
        for item in provider.actor_relationships
        for resolved in expand_item(
            item,
            {"source": item.source, "target": item.target, "relationship": item.relationship},
        )
    ]
    canonical["claims"] = [
        resolved
        for item in provider.claims
        for resolved in expand_item(
            item,
            {"statement": item.statement, "claim_type": item.claim_type},
        )
    ]
    canonical["mechanisms"] = [
        resolved
        for item in provider.mechanisms
        for resolved in expand_item(
            item,
            {"label": item.label, "relation": item.relation},
        )
    ]
    canonical["mechanism_relationships"] = [
        resolved
        for item in provider.mechanism_relationships
        for resolved in expand_item(
            item,
            {"source": item.source, "target": item.target, "relationship": item.relationship},
        )
    ]
    canonical["evidence"] = [
        {"page": passage.page, "quote": passage.text}
        for item in provider.evidence
        for passage in resolve_many(item.evidence_ids)
    ]
    canonical["assumptions"] = [
        resolved
        for item in provider.assumptions
        for resolved in expand_item(item, {"statement": item.statement})
    ]
    canonical["risks"] = [
        resolved
        for item in provider.risks
        for resolved in expand_item(
            item,
            {"title": item.title, "description": item.description, "trade_off": item.trade_off},
        )
    ]
    canonical["metrics"] = [
        resolved
        for item in provider.metrics
        for resolved in expand_item(
            item,
            {"name": item.name, "definition": item.definition, "value": item.value, "unit": item.unit},
        )
    ]
    canonical["uncertainties"] = [
        resolved
        for item in provider.uncertainties
        for resolved in expand_item(
            item,
            {"issue": item.issue, "why_uncertain": item.why_uncertain},
        )
    ]
    canonical["glossary_terms"] = [
        resolved
        for item in provider.glossary_terms
        for resolved in expand_item(
            item,
            {"term": item.term, "definition": item.definition},
        )
    ]
    _separate_resource_like_actors(canonical)
    return canonical


def structural_diagnostic(
    *,
    raw_data: dict[str, Any] | None,
    normalized_data: dict[str, Any] | None,
    failure_stage: Literal[
        "transport",
        "json_parse",
        "schema",
        "citation",
        "semantic",
        "internal_application_error",
        "none",
    ],
    finish_reason: str | None,
    json_mode_requested: bool,
    schema_issues: tuple[SchemaValidationIssue, ...] = (),
    error: str | None = None,
    citation_failures: tuple[CitationGroundingDiagnostic, ...] = (),
    evidence_registry: list[EvidencePassage] | None = None,
    token_usage: TokenUsage | None = None,
) -> StructuralDiagnostic:
    return StructuralDiagnostic(
        failure_stage=failure_stage,
        top_level_keys=tuple(sorted(raw_data.keys())) if isinstance(raw_data, dict) else (),
        normalized_top_level_keys=tuple(sorted(normalized_data.keys())) if isinstance(normalized_data, dict) else (),
        fields=tuple(_structure_entries(raw_data)) if isinstance(raw_data, dict) else (),
        normalized_fields=tuple(_structure_entries(normalized_data)) if isinstance(normalized_data, dict) else (),
        schema_issues=schema_issues,
        finish_reason=finish_reason,
        json_mode_requested=json_mode_requested,
        error=error,
        citation_failures=citation_failures,
        evidence_registry_size_by_page=evidence_registry_counts(evidence_registry or ()),
        provider_item_counts=provider_item_counts(raw_data),
        token_usage=token_usage,
        truncated=finish_reason == "length",
    )


def evidence_registry_counts(registry: list[EvidencePassage] | tuple[EvidencePassage, ...]) -> tuple[PageEvidenceCount, ...]:
    counts: dict[int, int] = {}
    for passage in registry:
        counts[passage.page] = counts.get(passage.page, 0) + 1
    return tuple(PageEvidenceCount(page=page, count=counts[page]) for page in sorted(counts))


def provider_item_counts(payload: dict[str, Any] | None) -> tuple[ProviderItemCount, ...]:
    if not isinstance(payload, dict):
        return ()
    normalized = _normalize_key_aliases(payload)
    counts: list[ProviderItemCount] = [
        ProviderItemCount("document_profile", 1 if normalized.get("document_profile") else 0)
    ]
    for field_name in SECTION_LIST_FIELDS:
        value = normalized.get(field_name)
        counts.append(ProviderItemCount(field_name, len(value) if isinstance(value, list) else 0))
    return tuple(counts)


def is_suspicious_empty_extraction(
    chunk: TextChunk,
    evidence_registry: list[EvidencePassage],
    extract: SectionExtract,
) -> bool:
    return (
        bool(evidence_registry)
        and chunk_has_substantive_text(chunk, evidence_registry)
        and section_extract_supported_item_count(extract) == 0
    )


def should_retry_suspicious_abstention(
    result: ExtractionJobResult,
    chunk: TextChunk,
    evidence_registry: list[EvidencePassage],
) -> bool:
    if not chunk_has_substantive_text(chunk, evidence_registry):
        return False
    if result.failure_category == "suspicious_empty_extraction":
        return True
    if result.failure_category != "response_schema":
        return False
    if result.error == "ProviderEvidenceResolutionError: no_relevant_content_on_content_bearing_chunk":
        return True
    if result.error == "no_relevant_content_on_content_bearing_chunk":
        return True
    return any(
        issue.issue in {
            "supported_content_with_no_semantic_items",
            "no_relevant_content_on_content_bearing_chunk",
        }
        for issue in result.schema_validation_issues
    )


def section_extract_supported_item_count(extract: SectionExtract) -> int:
    total = 1 if extract.document_profile is not None else 0
    for field_name in SECTION_LIST_FIELDS:
        total += len(getattr(extract, field_name))
    return total


def chunk_has_substantive_text(chunk: TextChunk, evidence_registry: list[EvidencePassage]) -> bool:
    passages_by_page = {item.page: 0 for item in evidence_registry}
    for item in evidence_registry:
        passages_by_page[item.page] += 1
    page_map = chunk_page_text_map(chunk)
    for page, text in page_map.items():
        if _page_has_substantive_text(text, passages_by_page.get(page, 0)):
            return True
    return False


def _page_has_substantive_text(text: str, passage_count: int) -> bool:
    words = re.findall(r"[A-Za-z0-9]+", text)
    return len(words) >= 60 or len(text.strip()) >= 400 or passage_count >= 4


def _strip_markdown_json_fence(payload: str) -> str:
    text = payload.strip()
    match = re.fullmatch(r"```(?:json|JSON)?\s*(.*?)\s*```", text, flags=re.DOTALL)
    if match:
        return match.group(1).strip()
    return text


def _normalize_key_aliases(value: Any) -> Any:
    if isinstance(value, list):
        return [_normalize_key_aliases(item) for item in value]
    if not isinstance(value, dict):
        return value
    normalized: dict[str, Any] = {}
    for key, item in value.items():
        normalized_key = KEY_ALIASES.get(key, key)
        normalized[normalized_key] = _normalize_key_aliases(item)
    return normalized


def _separate_resource_like_actors(payload: dict[str, Any]) -> None:
    actors = payload.get("actors")
    resources = payload.get("resources")
    if not isinstance(actors, list):
        return
    if resources is None:
        resources = []
        payload["resources"] = resources
    if not isinstance(resources, list):
        return

    kept_actors: list[Any] = []
    for actor in actors:
        if isinstance(actor, dict) and _is_resource_like_actor_object(actor):
            resources.append(_resource_from_actor_object(actor))
        else:
            kept_actors.append(actor)
    payload["actors"] = kept_actors


def _is_resource_like_actor_object(actor: dict[str, Any]) -> bool:
    actor_type = _normalized_token(actor.get("actor_type"))
    name = _normalized_token(actor.get("name"))
    resource_terms = {
        "resource",
        "entity",
        "asset",
        "assets",
        "stablecoin",
        "stablecoins",
        "token",
        "tokens",
        "reserve",
        "reserves",
        "cash",
        "collateral",
        "redemption",
    }
    return actor_type in resource_terms or name in resource_terms


def _resource_from_actor_object(actor: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": actor.get("name"),
        "entity_type": actor.get("actor_type") or actor.get("entity_type"),
        "description": actor.get("role") or actor.get("description"),
        "page": actor.get("page"),
        "quote": actor.get("quote"),
    }


def _normalized_token(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    normalized = re.sub(r"[^a-z0-9]+", " ", value.casefold())
    return normalized.strip()


def _structure_entries(value: Any, path: str = "<root>", depth: int = 0) -> list[JsonStructureEntry]:
    if depth > 3:
        return []
    json_type = _json_type(value)
    keys = tuple(sorted(value.keys())) if isinstance(value, dict) else ()
    entries = [JsonStructureEntry(path=path, json_type=json_type, keys=keys)]
    if isinstance(value, dict):
        for key, item in sorted(value.items()):
            entries.extend(_structure_entries(item, f"{path}.{key}" if path != "<root>" else key, depth + 1))
    elif isinstance(value, list) and value:
        first = value[0]
        entries.extend(_structure_entries(first, f"{path}[]", depth + 1))
    return entries


def _json_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, str):
        return "string"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _json_error_summary(exc: json.JSONDecodeError) -> str:
    return f"{exc.msg} at position {exc.pos}"


def _schema_validation_issues(exc: ValidationError) -> tuple[SchemaValidationIssue, ...]:
    return tuple(_schema_issue_from_error(error) for error in exc.errors())


def _schema_issue_from_error(error: dict) -> SchemaValidationIssue:
    path = ".".join(str(part) for part in error.get("loc", ())) or "<root>"
    issue_type = str(error.get("type", "validation_error"))
    return SchemaValidationIssue(
        path=path,
        issue=_schema_issue_label(issue_type, error),
        expected_type=_expected_json_type(issue_type),
        received_type=_received_json_type(error),
    )


def _schema_issue_label(issue_type: str, error: dict | None = None) -> str:
    if issue_type == "value_error" and error:
        ctx_error = (error.get("ctx") or {}).get("error")
        if ctx_error is not None:
            return str(ctx_error)
    if issue_type == "missing":
        return "missing field"
    if issue_type == "extra_forbidden":
        return "extra field"
    return issue_type.replace("_", " ")


def _expected_json_type(issue_type: str) -> str:
    if issue_type == "missing":
        return "required field"
    if issue_type == "extra_forbidden":
        return "field not allowed"
    if issue_type.startswith("string"):
        if issue_type == "string_too_long":
            return "string length within configured maximum"
        return "string"
    if issue_type.startswith("int"):
        return "integer"
    if issue_type.startswith("float"):
        return "number"
    if issue_type.startswith("bool"):
        return "boolean"
    if issue_type.startswith("list"):
        return "array"
    if issue_type.startswith("dict") or issue_type.startswith("model"):
        return "object"
    if issue_type.startswith("literal"):
        return "one of allowed literals"
    return "valid JSON value"


def _received_json_type(error: dict) -> str:
    if error.get("type") == "missing":
        return "missing"
    value = error.get("input", None)
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, str):
        if error.get("type") == "string_too_long":
            return f"string length {len(value)}"
        return "string"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _retry_messages(messages: list[dict[str, str]], feedback: str) -> list[dict[str, str]]:
    return [
        *messages,
        {
            "role": "user",
            "content": (
                feedback
                + " Return one valid SectionExtract JSON object only, with the original chunk_id and pages. "
                "Do not include prose. Do not include unsupported items."
            ),
        },
    ]


def _chat_completion_content(
    *,
    client: OpenAI,
    model: str,
    messages: list[dict[str, str]],
    response_format: dict[str, str] | None,
    max_tokens: int,
    token_parameter: Literal["max_tokens", "max_completion_tokens"] = "max_tokens",
    deadline_seconds: int | None = None,
    transport_config: DoublewordTransportConfig | None = None,
) -> ChatCompletionPayload:
    kwargs = {
        "model": model,
        "messages": messages,
        "temperature": 0,
    }
    kwargs[token_parameter] = max_tokens
    if response_format is not None:
        kwargs["response_format"] = response_format
    if transport_config is not None and deadline_seconds is not None:
        return _create_chat_completion_with_process_deadline(
            transport_config=transport_config,
            kwargs=kwargs,
            deadline_seconds=deadline_seconds,
        )
    response = client.chat.completions.create(**kwargs)
    return _payload_from_response(response)


def _payload_from_response(response: object, *, provider_request_id: str | None = None) -> ChatCompletionPayload:
    choice = response.choices[0]
    return ChatCompletionPayload(
        content=choice.message.content or "",
        finish_reason=getattr(choice, "finish_reason", None),
        token_usage=_token_usage_from_response(response),
        provider_request_id=provider_request_id or getattr(response, "_request_id", None),
    )


def _create_chat_completion_with_process_deadline(
    *,
    transport_config: DoublewordTransportConfig,
    kwargs: dict,
    deadline_seconds: int,
) -> ChatCompletionPayload:
    timeout = max(1, int(deadline_seconds))
    env = _isolated_worker_env(transport_config)
    process = subprocess.Popen(
        [sys.executable, "-c", _SUBPROCESS_WORKER_CODE],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        env=env,
        cwd=str(Path.cwd()),
    )
    try:
        stdout, stderr = process.communicate(json.dumps(kwargs), timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        process.kill()
        process.communicate(timeout=5)
        raise ProviderDeadlineExceeded(
            f"provider_deadline_exceeded after {timeout} seconds"
        ) from exc
    if process.returncode != 0:
        raise ProviderTransportError(_sanitize_worker_error(stderr) or "provider process failed")
    try:
        result = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise ProviderTransportError("provider process returned malformed control payload") from exc
    if result.get("status") == "ok":
        return ChatCompletionPayload(
            content=result.get("content") or "",
            finish_reason=result.get("finish_reason"),
            token_usage=TokenUsage(
                prompt_tokens=result.get("prompt_tokens"),
                completion_tokens=result.get("completion_tokens"),
                total_tokens=result.get("total_tokens"),
            ),
            provider_request_id=result.get("provider_request_id"),
        )
    raise ProviderTransportError(result.get("error") or "provider transport error")


_SUBPROCESS_WORKER_CODE = r"""
import json
import os
import sys

from openai import OpenAI

payload = {"status": "error", "error": "provider worker did not complete"}
try:
    kwargs = json.loads(sys.stdin.read())
    client = OpenAI(
        api_key=os.environ["SAGEBRIEF_PROVIDER_API_KEY"],
        base_url=os.environ["SAGEBRIEF_PROVIDER_BASE_URL"],
        timeout=int(os.environ["SAGEBRIEF_PROVIDER_TIMEOUT_SECONDS"]),
        max_retries=0,
    )
    raw_response = client.chat.completions.with_raw_response.create(**kwargs)
    response = raw_response.parse()
    choice = response.choices[0]
    usage = getattr(response, "usage", None)
    payload = {
        "status": "ok",
        "content": choice.message.content or "",
        "finish_reason": getattr(choice, "finish_reason", None),
        "prompt_tokens": getattr(usage, "prompt_tokens", None) if usage is not None else None,
        "completion_tokens": getattr(usage, "completion_tokens", None) if usage is not None else None,
        "total_tokens": getattr(usage, "total_tokens", None) if usage is not None else None,
        "provider_request_id": raw_response.headers.get("x-request-id"),
    }
except Exception as exc:
    payload = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
print(json.dumps(payload), end="")
"""


def _isolated_worker_env(transport_config: DoublewordTransportConfig) -> dict[str, str]:
    env = dict(os.environ)
    env["SAGEBRIEF_PROVIDER_API_KEY"] = transport_config.api_key
    env["SAGEBRIEF_PROVIDER_BASE_URL"] = transport_config.base_url
    env["SAGEBRIEF_PROVIDER_TIMEOUT_SECONDS"] = str(transport_config.timeout_seconds)
    src_path = str((Path.cwd() / "src").resolve())
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = src_path if not existing_pythonpath else src_path + os.pathsep + existing_pythonpath
    return env


def _sanitize_worker_error(stderr: str) -> str:
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    if not lines:
        return ""
    return sanitize_provider_error(RuntimeError(lines[-1]))


def _isolated_chat_completion_worker(queue: multiprocessing.Queue, config: dict[str, Any], kwargs: dict) -> None:
    try:
        client = OpenAI(
            api_key=config["api_key"],
            base_url=config["base_url"],
            timeout=_httpx_timeout(int(config["timeout_seconds"])),
            max_retries=0,
        )
        raw_response = client.chat.completions.with_raw_response.create(**kwargs)
        provider_request_id = raw_response.headers.get("x-request-id")
        response = raw_response.parse()
        payload = _payload_from_response(response, provider_request_id=provider_request_id)
        usage = payload.token_usage
        queue.put(
            {
                "status": "ok",
                "content": payload.content,
                "finish_reason": payload.finish_reason,
                "prompt_tokens": usage.prompt_tokens if usage else None,
                "completion_tokens": usage.completion_tokens if usage else None,
                "total_tokens": usage.total_tokens if usage else None,
                "provider_request_id": payload.provider_request_id,
            }
        )
    except Exception as exc:
        queue.put({"status": "error", "error": sanitize_provider_error(exc)})


def _process_context() -> multiprocessing.context.BaseContext:
    return multiprocessing.get_context("spawn")


def _start_attempt_record(
    *,
    document_hash: str,
    chunk: TextChunk,
    call_type: Literal["initial", "automatic_validation_retry", "corrective_abstention_retry"],
    deadline_seconds: int | None,
    provider_name: str = "doubleword",
    model: str | None = None,
) -> ProviderAttemptRecord:
    return ProviderAttemptRecord(
        attempt_id=f"dw_{uuid4().hex[:12]}",
        document_hash=document_hash,
        chunk_id=chunk.id,
        pages=tuple(chunk.pages),
        call_type=call_type,
        started_at=_utc_now(),
        configured_deadline_seconds=deadline_seconds,
        provider_name=provider_name,
        model=model,
    )


def _complete_attempt_record(
    record: ProviderAttemptRecord,
    *,
    terminal_status: str,
    sanitized_error_code: str | None = None,
    provider_request_id: str | None = None,
) -> ProviderAttemptRecord:
    completed_at = _utc_now()
    elapsed = max(0.0, _parse_utc(completed_at) - _parse_utc(record.started_at))
    return replace(
        record,
        terminal_status=terminal_status,
        completed_at=completed_at,
        elapsed_seconds=round(elapsed, 3),
        sanitized_error_code=sanitized_error_code,
        provider_request_id=provider_request_id,
    )


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _parse_utc(value: str) -> float:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def _write_attempt_event(record: ProviderAttemptRecord) -> None:
    try:
        ATTEMPT_LOG_PATH.parent.mkdir(exist_ok=True)
        with ATTEMPT_LOG_PATH.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(_attempt_record_payload(record), sort_keys=True) + "\n")
    except OSError:
        return


def _attempt_record_payload(record: ProviderAttemptRecord) -> dict[str, Any]:
    return {
        "attempt_id": record.attempt_id,
        "document_hash": record.document_hash,
        "chunk_id": record.chunk_id,
        "pages": list(record.pages),
        "call_type": record.call_type,
        "provider_name": record.provider_name,
        "model": record.model,
        "started_at": record.started_at,
        "configured_deadline_seconds": record.configured_deadline_seconds,
        "terminal_status": record.terminal_status,
        "completed_at": record.completed_at,
        "elapsed_seconds": record.elapsed_seconds,
        "sanitized_error_code": record.sanitized_error_code,
        "provider_request_id": record.provider_request_id,
        "extraction_contract_version": record.extraction_contract_version,
    }


def _emit_progress(
    callback: Callable[..., None] | None,
    index: int,
    total: int,
    chunk_id: str,
    state: Literal["starting", "waiting", "passed", "failed"],
) -> None:
    if callback is None:
        return
    callback(index, total, chunk_id, state)


def _transport_failure_result(
    *,
    chunk: TextChunk,
    category: str,
    stage: Literal["transport", "provider_deadline_exceeded"],
    error: str,
    json_mode: bool,
) -> ExtractionJobResult:
    return ExtractionJobResult(
        chunk_id=chunk.id,
        extract=None,
        error=error,
        failure_category=category,
        structural_diagnostic=StructuralDiagnostic(
            failure_stage=stage,
            json_mode_requested=json_mode,
            error=error,
        ),
    )


def _token_usage_from_response(response: object) -> TokenUsage | None:
    usage = getattr(response, "usage", None)
    if usage is None:
        return None
    return TokenUsage(
        prompt_tokens=getattr(usage, "prompt_tokens", None),
        completion_tokens=getattr(usage, "completion_tokens", None),
        total_tokens=getattr(usage, "total_tokens", None),
    )
