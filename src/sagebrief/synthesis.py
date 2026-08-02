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


class SynthesisError(RuntimeError):
    def __init__(self, stage: str, message: str):
        super().__init__(message)
        self.stage = stage
        self.sanitized_message = message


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
    first_payload = _call_kimi(settings, completion, messages)
    try:
        briefing = _validate_payload(first_payload, document=document, registry=registry)
        return SynthesisResult(briefing=briefing, cache_key=cache_key, repair_used=False)
    except SynthesisError as first_error:
        repair_messages = [
            *messages,
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "task": "Return one corrected JSON object only.",
                        "constraints": [
                            "Use the same allowed citation IDs.",
                            "Do not invent or alter quotations.",
                            "Do not add outside knowledge.",
                            "Correct only the field-path validation issues.",
                        ],
                        "validation_errors": first_error.sanitized_message,
                        "invalid_json": first_payload,
                        "strict_schema": schema,
                        "allowed_citation_ids": [item.id for item in registry],
                    },
                    ensure_ascii=False,
                ),
            },
        ]
        repaired_payload = _call_kimi(settings, completion, repair_messages)
        briefing = _validate_payload(repaired_payload, document=document, registry=registry)
        return SynthesisResult(briefing=briefing, cache_key=cache_key, repair_used=True)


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


def _call_kimi(
    settings: Settings,
    completion: Callable[..., KimiCompletion],
    messages: list[dict[str, str]],
) -> str:
    try:
        result = completion(settings, messages=messages, response_format={"type": "json_object"})
    except Exception as exc:
        raise SynthesisError("ai& connection", _sanitize_text(f"{type(exc).__name__}: {exc}")) from exc
    if result.finish_reason == "length":
        raise SynthesisError("empty/truncated completion", "completion ended because the token cap was reached")
    if not result.content.strip():
        raise SynthesisError("empty/truncated completion", "completion did not contain visible JSON content")
    return result.content


def _validate_payload(
    payload: str,
    *,
    document: ExtractedDocument,
    registry: list[AllowedCitation],
) -> Briefing:
    try:
        data = parse_json_object(payload)
    except Exception as exc:
        raise SynthesisError("JSON parsing", _sanitize_text(f"{type(exc).__name__}: {exc}")) from exc

    try:
        adapted = resolve_citations_from_registry(data, registry)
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


def resolve_citations_from_registry(payload: dict[str, Any], registry: list[AllowedCitation]) -> dict[str, Any]:
    candidate = copy.deepcopy(payload)
    registry_by_id = {item.id: item for item in registry}
    allowed_ids = set(registry_by_id)
    _reject_resource_like_actors(candidate)
    _reject_modified_evidence(candidate, registry_by_id)
    used_ids = _collect_citation_ids(candidate)
    unknown = sorted(used_ids - allowed_ids)
    if unknown:
        raise SynthesisError("semantic/citation validation", "unknown citation IDs: " + ", ".join(unknown[:12]))
    if len(used_ids) < 3:
        raise SynthesisError("semantic/citation validation", "at least three unique source citations are required")
    candidate["evidence"] = [
        {
            "id": citation_id,
            "page": registry_by_id[citation_id].page,
            "section": "Validated source excerpt",
            "quote": registry_by_id[citation_id].quote,
        }
        for citation_id in sorted(used_ids)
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
                    "strict_final_schema": schema,
                    "synthesis_protocol": {
                        "specialization": "stablecoin_system",
                        "discussion_question_count": 5,
                        "evidence_policy": (
                            "Reference only allowed citation IDs. The application resolves evidence "
                            "quotes and page numbers from the registry after synthesis."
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


def _collect_citation_ids(candidate: dict[str, Any]) -> set[str]:
    ids: set[str] = set()
    ids.update(_list_citation_ids(candidate.get("overview", {})))
    ids.update(_list_citation_ids(candidate.get("mechanism", {})))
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
        for item in candidate.get(field_name, []) or []:
            ids.update(_list_citation_ids(item))
    for edge in (candidate.get("mechanism", {}) or {}).get("edges", []) or []:
        ids.update(_list_citation_ids(edge))
    return ids


def _list_citation_ids(item: Any) -> list[str]:
    if not isinstance(item, dict):
        return []
    value = item.get("citation_ids") or []
    return [citation_id for citation_id in value if isinstance(citation_id, str)]


def _reject_modified_evidence(candidate: dict[str, Any], registry_by_id: dict[str, AllowedCitation]) -> None:
    for evidence in candidate.get("evidence", []) or []:
        if not isinstance(evidence, dict):
            continue
        evidence_id = evidence.get("id")
        if evidence_id not in registry_by_id:
            continue
        allowed = registry_by_id[evidence_id]
        if "page" in evidence and evidence["page"] != allowed.page:
            raise SynthesisError("semantic/citation validation", f"{evidence_id} changed page number")
        if "quote" in evidence and evidence["quote"] != allowed.quote:
            raise SynthesisError("semantic/citation validation", f"{evidence_id} modified quotation")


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
