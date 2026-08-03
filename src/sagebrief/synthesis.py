from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

from .config import Settings
from .integrations.aiand import KimiCompletion, kimi_json_completion, parse_json_object
from .models import Briefing, CitationRecord, ExtractedDocument, MergedItem, MergedSectionAnalysis
from .validation import validate_briefing_payload


SYNTHESIS_PROMPT_VERSION = "stablecoin_synthesis_registry_v1"
SCHEMA_VERSION = "1.0.0"
MAX_RESOLVED_EVIDENCE_ITEMS = 40
SYNTHESIS_CONTRACT_VERSION = "stage4_kimi_single_call_v1"


@dataclass(frozen=True)
class AllowedCitation:
    id: str
    source_citation_id: str
    page: int
    quote: str


@dataclass(frozen=True)
class SynthesisResult:
    briefing: Briefing
    cache_key: str
    repair_used: bool = False
    initial_kimi_calls: int = 1
    automatic_kimi_retries: int = 0
    validation_repairs: int = 0
    synthesis_contract_version: str = SYNTHESIS_CONTRACT_VERSION
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


class SynthesisError(RuntimeError):
    def __init__(
        self,
        stage: str,
        message: str,
        *,
        finish_reason: str | None = None,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        total_tokens: int | None = None,
    ):
        super().__init__(message)
        self.stage = stage
        self.sanitized_message = message
        self.finish_reason = finish_reason
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = total_tokens


def synthesize_briefing_with_kimi(
    *,
    document: ExtractedDocument,
    merged: MergedSectionAnalysis,
    document_hash: str,
    settings: Settings,
    schema_path: Path,
    completion: Callable[..., KimiCompletion] = kimi_json_completion,
) -> SynthesisResult:
    registry = build_allowed_citation_registry(merged.citations)
    cache_key = synthesis_cache_key(
        document_hash=document_hash,
        merged=merged,
        model_id=settings.aiand_model,
    )
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    messages = _messages(document=document, merged=merged, registry=registry, schema=schema)
    completion_result = _call_kimi(settings, completion, messages)
    try:
        briefing = _validate_payload(
            completion_result.content,
            document=document,
            registry=registry,
            document_hash=document_hash,
        )
    except SynthesisError as exc:
        raise _with_completion_metadata(exc, completion_result) from exc
    return SynthesisResult(
        briefing=briefing,
        cache_key=cache_key,
        repair_used=False,
        initial_kimi_calls=1,
        automatic_kimi_retries=0,
        validation_repairs=0,
        synthesis_contract_version=SYNTHESIS_CONTRACT_VERSION,
        finish_reason=completion_result.finish_reason,
        prompt_tokens=completion_result.prompt_tokens,
        completion_tokens=completion_result.completion_tokens,
        total_tokens=completion_result.total_tokens,
    )


def build_allowed_citation_registry(citations: Iterable[CitationRecord]) -> list[AllowedCitation]:
    registry: list[AllowedCitation] = []
    for index, citation in enumerate(citations, start=1):
        registry.append(
            AllowedCitation(
                id=f"ev_{index:03d}",
                source_citation_id=citation.id,
                page=citation.page,
                quote=citation.quote,
            )
        )
    return registry


def deterministic_briefing_id(document_hash: str, *, contract_version: str = SYNTHESIS_CONTRACT_VERSION) -> str:
    digest = hashlib.sha256(f"{document_hash}:{contract_version}".encode("utf-8")).hexdigest()
    return f"brief_{digest[:12]}"


def synthesis_cache_key(*, document_hash: str, merged: MergedSectionAnalysis, model_id: str) -> str:
    payload = {
        "document_hash": document_hash,
        "merged_hash": merged_extraction_hash(merged),
        "model_id": model_id,
        "prompt_version": SYNTHESIS_PROMPT_VERSION,
        "schema_version": SCHEMA_VERSION,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def merged_extraction_hash(merged: MergedSectionAnalysis) -> str:
    payload = merged.model_dump(mode="json")
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def sanitize_synthesis_error(exc: Exception) -> str:
    if isinstance(exc, SynthesisError):
        return f"{exc.stage}: {exc.sanitized_message}"
    return f"{type(exc).__name__}: {_sanitize_text(str(exc))}"


def _with_completion_metadata(exc: SynthesisError, completion: KimiCompletion) -> SynthesisError:
    return SynthesisError(
        exc.stage,
        exc.sanitized_message,
        finish_reason=completion.finish_reason,
        prompt_tokens=completion.prompt_tokens,
        completion_tokens=completion.completion_tokens,
        total_tokens=completion.total_tokens,
    )


def _call_kimi(
    settings: Settings,
    completion: Callable[..., KimiCompletion],
    messages: list[dict[str, str]],
) -> KimiCompletion:
    try:
        result = completion(settings, messages=messages, response_format={"type": "json_object"})
    except Exception as exc:
        raise SynthesisError("ai& connection", _sanitize_text(f"{type(exc).__name__}: {exc}")) from exc
    if result.finish_reason == "length":
        raise SynthesisError("empty/truncated completion", "completion ended because the token cap was reached")
    if not result.content.strip():
        raise SynthesisError("empty/truncated completion", "completion did not contain visible JSON content")
    return result


def _validate_payload(
    payload: str,
    *,
    document: ExtractedDocument,
    registry: list[AllowedCitation],
    document_hash: str,
) -> Briefing:
    try:
        data = parse_json_object(payload)
    except Exception as exc:
        raise SynthesisError("JSON parsing", _sanitize_text(f"{type(exc).__name__}: {exc}")) from exc

    try:
        adapted = resolve_citations_from_registry(data, registry, document_hash=document_hash)
    except SynthesisError:
        raise
    except Exception as exc:
        raise SynthesisError("semantic/citation validation", _sanitize_text(str(exc))) from exc

    try:
        return validate_briefing_payload(
            adapted,
            pages=_registry_pages(registry),
            filename=document.filename,
            page_count=document.page_count,
        )
    except Exception as exc:
        message = _sanitize_validation_error(exc)
        stage = "schema validation" if "schema" in message.lower() else "semantic/citation validation"
        raise SynthesisError(stage, message) from exc


def resolve_citations_from_registry(
    payload: dict[str, Any],
    registry: list[AllowedCitation],
    *,
    document_hash: str,
) -> dict[str, Any]:
    candidate = copy.deepcopy(payload)
    _reject_provider_controlled_root_fields(candidate)
    candidate["briefing_id"] = deterministic_briefing_id(document_hash)
    registry_by_id = {item.id: item for item in registry}
    allowed_ids = set(registry_by_id)
    _reject_resource_like_actors(candidate)
    _reject_provider_controlled_evidence_fields(candidate)
    _reject_uncited_required_items(candidate)
    citation_references = list(_iter_citation_references(candidate))
    used_ids = _unique_in_first_use_order(citation_id for _, citation_id in citation_references)
    used_id_set = set(used_ids)
    unknown = sorted(used_id_set - allowed_ids)
    if unknown:
        raise SynthesisError("semantic/citation validation", "unknown citation IDs: " + ", ".join(unknown[:12]))
    if len(used_ids) < 3:
        raise SynthesisError("semantic/citation validation", "at least three unique source citations are required")
    if len(used_ids) > MAX_RESOLVED_EVIDENCE_ITEMS:
        raise SynthesisError(
            "semantic/citation validation",
            (
                "too_many_unique_citation_ids: "
                f"field_path=evidence unique_citation_ids={len(used_ids)} "
                f"limit={MAX_RESOLVED_EVIDENCE_ITEMS} total_citation_references={len(citation_references)}"
            ),
        )
    candidate["evidence"] = [
        {
            "id": citation_id,
            "page": registry_by_id[citation_id].page,
            "section": "Validated source excerpt",
            "quote": registry_by_id[citation_id].quote,
        }
        for citation_id in used_ids
    ]
    return candidate


def _messages(
    *,
    document: ExtractedDocument,
    merged: MergedSectionAnalysis,
    registry: list[AllowedCitation],
    schema: dict[str, Any],
) -> list[dict[str, str]]:
    registry_payload = [
        {"citation_id": item.id, "page": item.page, "quote": item.quote}
        for item in registry
    ]
    provider_schema = _provider_response_schema(schema)
    return [
        {
            "role": "system",
            "content": (
                "You synthesize the final SageBrief JSON for a stablecoin_system document. "
                "Use only the supplied validated Doubleword extraction and allowed citation registry. "
                "Do not use outside knowledge. Do not create, paraphrase, or modify quotations or page numbers. "
                "All citation_ids must reference allowed ev_### IDs. Return exactly one JSON object."
            ),
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "provider_response_schema": provider_schema,
                    "canonical_final_schema": {
                        "note": "The application adds briefing_id before canonical validation.",
                        "briefing_id_pattern": "^brief_[a-z0-9]{12}$",
                    },
                    "provider_response_contract": {
                        "briefing_id": (
                            "Do not include briefing_id. It is application-owned and derived "
                            "deterministically from document provenance."
                        ),
                        "evidence": (
                            "Return evidence as ID-only objects such as {'id': 'ev_001'}; "
                            "the application deterministically resolves page, quote, filename, and offsets."
                        ),
                        "document_wide_unique_citation_limit": MAX_RESOLVED_EVIDENCE_ITEMS,
                    },
                    "synthesis_protocol": {
                        "specialization": "stablecoin_system",
                        "discussion_question_count": 5,
                        "evidence_policy": (
                            "Reference only allowed citation IDs. The application resolves evidence "
                            "quotes and page numbers from the registry after synthesis. Do not include "
                            "page, quote, filename, or offset fields in your evidence output. Use at most "
                            f"{MAX_RESOLVED_EVIDENCE_ITEMS} unique citation IDs across the complete briefing. "
                            "Reuse the same evidence IDs across related statements instead of selecting new "
                            "IDs for every sentence."
                        ),
                    },
                    "document": {
                        "filename": document.filename,
                        "page_count": document.page_count,
                        "language": "en",
                    },
                    "validated_doubleword_merge": _merged_prompt_payload(merged, registry),
                    "allowed_citation_registry": registry_payload,
                },
                ensure_ascii=False,
            ),
        },
    ]


def _merged_prompt_payload(merged: MergedSectionAnalysis, registry: list[AllowedCitation]) -> dict[str, Any]:
    citation_id_map = {item.source_citation_id: item.id for item in registry}
    return {
        "document_profile_candidates": [
            _remap_profile_citations(item.model_dump(mode="json"), citation_id_map)
            for item in merged.document_profiles
        ],
        "actors": _items_for_prompt(merged.actors, citation_id_map),
        "resources": _items_for_prompt(merged.resources, citation_id_map),
        "actor_resource_relationships": _items_for_prompt(merged.actor_relationships, citation_id_map),
        "claims": _items_for_prompt(merged.claims, citation_id_map),
        "mechanism_steps": _items_for_prompt(merged.mechanisms, citation_id_map),
        "mechanism_edges": _items_for_prompt(merged.mechanism_relationships, citation_id_map),
        "assumptions": _items_for_prompt(merged.assumptions, citation_id_map),
        "evidence": _items_for_prompt(merged.evidence, citation_id_map),
        "risks_and_tradeoffs": _items_for_prompt(merged.risks, citation_id_map),
        "metrics_and_definitions": _items_for_prompt(merged.metrics, citation_id_map),
        "uncertainties": _items_for_prompt(merged.uncertainties, citation_id_map),
        "glossary_candidates": _items_for_prompt(merged.glossary_terms, citation_id_map),
    }


def _items_for_prompt(items: list[MergedItem], citation_id_map: dict[str, str]) -> list[dict[str, Any]]:
    return [
        {
            "id": item.id,
            "title": item.title,
            "details": item.details,
            "citation_ids": [
                citation_id_map[citation_id]
                for citation_id in item.citation_ids
                if citation_id in citation_id_map
            ],
        }
        for item in items
    ]


def _remap_profile_citations(profile: dict[str, Any], citation_id_map: dict[str, str]) -> dict[str, Any]:
    profile["citation_ids"] = [
        citation_id_map[citation_id]
        for citation_id in profile.get("citation_ids", [])
        if citation_id in citation_id_map
    ]
    return profile


def _provider_response_schema(schema: dict[str, Any]) -> dict[str, Any]:
    provider_schema = copy.deepcopy(schema)
    required = provider_schema.get("required")
    if isinstance(required, list):
        provider_schema["required"] = [field for field in required if field != "briefing_id"]
    properties = provider_schema.get("properties")
    if isinstance(properties, dict):
        properties.pop("briefing_id", None)
    return provider_schema


def _collect_citation_ids(candidate: dict[str, Any]) -> set[str]:
    ids: set[str] = set()
    ids.update(citation_id for _, citation_id in _iter_citation_references(candidate))
    return ids


def _iter_citation_references(candidate: dict[str, Any]) -> Iterable[tuple[str, str]]:
    for citation_id in _list_citation_ids(candidate.get("overview", {})):
        yield "overview", citation_id
    for citation_id in _list_citation_ids(candidate.get("mechanism", {})):
        yield "mechanism", citation_id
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
        for index, item in enumerate(candidate.get(field_name, []) or [], start=1):
            item_id = item.get("id") or item.get("term") or f"{field_name}[{index}]" if isinstance(item, dict) else f"{field_name}[{index}]"
            for citation_id in _list_citation_ids(item):
                yield f"{field_name}.{item_id}", citation_id
    for edge in (candidate.get("mechanism", {}) or {}).get("edges", []) or []:
        edge_id = edge.get("id") if isinstance(edge, dict) else None
        for citation_id in _list_citation_ids(edge):
            yield f"mechanism.edges.{edge_id or 'edge'}", citation_id


def _unique_in_first_use_order(citation_ids: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for citation_id in citation_ids:
        if citation_id in seen:
            continue
        seen.add(citation_id)
        ordered.append(citation_id)
    return ordered


def _reject_uncited_required_items(candidate: dict[str, Any]) -> None:
    missing: list[str] = []
    for field_name in ("overview", "mechanism"):
        if isinstance(candidate.get(field_name), dict) and not _list_citation_ids(candidate[field_name]):
            missing.append(field_name)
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
        for index, item in enumerate(candidate.get(field_name, []) or [], start=1):
            if isinstance(item, dict) and not _list_citation_ids(item):
                item_id = item.get("id") or item.get("term") or f"{field_name}[{index}]"
                missing.append(str(item_id))
    mechanism = candidate.get("mechanism", {}) or {}
    for index, edge in enumerate(mechanism.get("edges", []) or [], start=1):
        if isinstance(edge, dict) and not _list_citation_ids(edge):
            missing.append(str(edge.get("id") or f"mechanism.edges[{index}]"))
    if missing:
        raise SynthesisError(
            "semantic/citation validation",
            "required factual content is missing citation IDs: " + ", ".join(missing[:12]),
        )


def _list_citation_ids(item: Any) -> list[str]:
    if not isinstance(item, dict):
        return []
    value = item.get("citation_ids") or []
    return [citation_id for citation_id in value if isinstance(citation_id, str)]


def _reject_provider_controlled_evidence_fields(candidate: dict[str, Any]) -> None:
    provider_controlled_fields = {
        "page",
        "quote",
        "filename",
        "source_filename",
        "offset",
        "start_offset",
        "end_offset",
    }
    for evidence in candidate.get("evidence", []) or []:
        if not isinstance(evidence, dict):
            continue
        evidence_id = evidence.get("id")
        blocked = sorted(field for field in provider_controlled_fields if field in evidence)
        if blocked:
            label = str(evidence_id) if evidence_id else "evidence item"
            raise SynthesisError(
                "semantic/citation validation",
                f"{label} included provider-controlled evidence fields: {', '.join(blocked)}",
            )


def _reject_provider_controlled_root_fields(candidate: dict[str, Any]) -> None:
    blocked = [field for field in ("briefing_id",) if field in candidate]
    if blocked:
        raise SynthesisError(
            "semantic/citation validation",
            "provider-controlled root fields: " + ", ".join(blocked),
        )


def _reject_resource_like_actors(candidate: dict[str, Any]) -> None:
    resource_names = {
        "stablecoin",
        "stablecoins",
        "token",
        "tokens",
        "reserve",
        "reserves",
        "cash",
        "collateral",
        "asset",
        "assets",
    }
    for actor in candidate.get("actors", []) or []:
        if not isinstance(actor, dict):
            continue
        name = str(actor.get("name", "")).strip().casefold()
        actor_type = str(actor.get("actor_type", "")).strip().casefold()
        if name in resource_names or actor_type in resource_names:
            raise SynthesisError("semantic/citation validation", "resource-like entity appears in actors")


def _registry_pages(registry: list[AllowedCitation]) -> dict[int, str]:
    pages: dict[int, list[str]] = {}
    for item in registry:
        pages.setdefault(item.page, []).append(item.quote)
    return {page: "\n".join(quotes) for page, quotes in pages.items()}


def _sanitize_validation_error(exc: Exception) -> str:
    return _sanitize_text(f"{type(exc).__name__}: {exc}")


def _sanitize_text(value: str) -> str:
    return " ".join(str(value).replace("\n", " ").split())[:900]
