from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

from .models import (
    CitationRecord,
    MergedDocumentProfileCandidate,
    MergedItem,
    MergedSectionAnalysis,
    SectionExtract,
    normalize_for_quote_match,
)


MERGED_FIELDS = (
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


def merge_section_extracts(
    extracts: Iterable[SectionExtract],
    *,
    prompt_version: str,
    model: str,
    document_hash: str,
    failed_chunks: Iterable[str] = (),
) -> MergedSectionAnalysis:
    citation_lookup: dict[tuple[str, int, str], str] = {}
    citation_records: list[CitationRecord] = []
    profile_candidates: list[MergedDocumentProfileCandidate] = []
    field_items: dict[str, dict[str, MergedItem]] = {field: {} for field in MERGED_FIELDS}

    for extract in sorted(extracts, key=lambda item: item.chunk_id):
        if extract.document_profile is not None:
            citation_id = _citation_id(
                citation_lookup,
                citation_records,
                extract.chunk_id,
                extract.document_profile.page,
                extract.document_profile.quote,
            )
            profile_candidates.append(
                MergedDocumentProfileCandidate(
                    id=f"profile_{len(profile_candidates) + 1:03d}",
                    chunk_id=extract.chunk_id,
                    document_type=extract.document_profile.document_type,
                    purpose=extract.document_profile.purpose,
                    structure_summary=extract.document_profile.structure_summary,
                    citation_ids=[citation_id],
                )
            )

        for field_name in MERGED_FIELDS:
            for candidate in getattr(extract, field_name):
                citation_id = _citation_id(
                    citation_lookup,
                    citation_records,
                    extract.chunk_id,
                    candidate.page,
                    candidate.quote,
                )
                merge_field = _merge_field_for_candidate(field_name, candidate)
                _merge_candidate(field_items[merge_field], merge_field, candidate, extract.chunk_id, citation_id)

    ordered_fields = {
        field: _stable_items(field, field_items[field])
        for field in MERGED_FIELDS
    }

    return MergedSectionAnalysis(
        prompt_version=prompt_version,
        model=model,
        document_hash=document_hash,
        document_profiles=profile_candidates,
        citations=citation_records,
        actors=ordered_fields["actors"],
        resources=ordered_fields["resources"],
        actor_relationships=ordered_fields["actor_relationships"],
        claims=ordered_fields["claims"],
        mechanisms=ordered_fields["mechanisms"],
        mechanism_relationships=ordered_fields["mechanism_relationships"],
        evidence=ordered_fields["evidence"],
        assumptions=ordered_fields["assumptions"],
        risks=ordered_fields["risks"],
        metrics=ordered_fields["metrics"],
        uncertainties=ordered_fields["uncertainties"],
        glossary_terms=ordered_fields["glossary_terms"],
        failed_chunks=sorted(set(failed_chunks)),
    )


def analysis_counts(analysis: MergedSectionAnalysis) -> dict[str, int | str]:
    profile = analysis.document_profiles[0] if analysis.document_profiles else None
    return {
        "document_type": profile.document_type if profile else "Not detected",
        "purpose": profile.purpose if profile else "Not detected",
        "actor_count": len(analysis.actors),
        "resource_count": len(analysis.resources),
        "claim_count": len(analysis.claims),
        "mechanism_count": len(analysis.mechanisms) + len(analysis.mechanism_relationships),
        "assumption_count": len(analysis.assumptions),
        "risk_count": len(analysis.risks),
        "term_count": len(analysis.glossary_terms),
        "unique_citation_count": len(analysis.citations),
        "citation_reference_count": _citation_reference_count(analysis),
    }


def _citation_id(
    citation_lookup: dict[tuple[str, int, str], str],
    citation_records: list[CitationRecord],
    chunk_id: str,
    page: int,
    quote: str,
) -> str:
    key = (chunk_id, page, normalize_for_quote_match(quote))
    existing = citation_lookup.get(key)
    if existing:
        return existing
    citation_id = f"cit_{len(citation_records) + 1:04d}"
    citation_lookup[key] = citation_id
    citation_records.append(CitationRecord(id=citation_id, chunk_id=chunk_id, page=page, quote=quote))
    return citation_id


def _merge_candidate(
    items_by_key: dict[str, MergedItem],
    field_name: str,
    candidate: Any,
    chunk_id: str,
    citation_id: str,
) -> None:
    title = _candidate_title(field_name, candidate)
    key = _dedupe_key(title)
    details = _candidate_details(candidate)
    existing = items_by_key.get(key)
    if existing is None:
        items_by_key[key] = MergedItem(
            id=f"{_field_prefix(field_name)}_000",
            item_type=field_name,
            title=title,
            details=details,
            chunk_ids=[chunk_id],
            citation_ids=[citation_id],
        )
        return

    if chunk_id not in existing.chunk_ids:
        existing.chunk_ids.append(chunk_id)
    if citation_id not in existing.citation_ids:
        existing.citation_ids.append(citation_id)
    for detail_key, detail_value in details.items():
        if detail_key not in existing.details and detail_value not in (None, "", []):
            existing.details[detail_key] = detail_value


def _stable_items(field_name: str, items_by_key: dict[str, MergedItem]) -> list[MergedItem]:
    items: list[MergedItem] = []
    for index, key in enumerate(sorted(items_by_key), start=1):
        item = items_by_key[key]
        items.append(item.model_copy(update={"id": f"{_field_prefix(field_name)}_{index:03d}"}))
    return items


def _candidate_title(field_name: str, candidate: Any) -> str:
    if field_name in {"actors", "resources"}:
        return candidate.name
    if field_name in {"actor_relationships", "mechanism_relationships"}:
        return f"{candidate.source} -> {candidate.target}: {candidate.relationship}"
    if field_name == "claims":
        return candidate.statement
    if field_name == "mechanisms":
        return f"{candidate.label}: {candidate.relation}"
    if field_name == "assumptions":
        return candidate.statement
    if field_name == "risks":
        return candidate.title
    if field_name == "metrics":
        return candidate.name
    if field_name == "uncertainties":
        return candidate.issue
    if field_name == "glossary_terms":
        return candidate.term
    return candidate.quote


def _candidate_details(candidate: Any) -> dict[str, Any]:
    return {
        key: value
        for key, value in candidate.model_dump().items()
        if key not in {"page", "quote"} and value not in (None, "", [])
    }


def _merge_field_for_candidate(field_name: str, candidate: Any) -> str:
    if field_name == "actors" and not _is_actor_candidate(candidate):
        return "resources"
    return field_name


def _is_actor_candidate(candidate: Any) -> bool:
    actor_type = _dedupe_key(getattr(candidate, "actor_type", ""))
    name = _dedupe_key(getattr(candidate, "name", ""))
    actor_types = {
        "issuer",
        "custodian",
        "market maker",
        "marketmaker",
        "user",
        "regulator",
        "organisation",
        "organization",
        "supplier",
        "affected stakeholder",
        "verifier",
        "authority",
        "administrator",
        "operator",
        "entity",
        "role",
    }
    resource_terms = {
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
        "redemption",
    }
    if actor_type in resource_terms or name in resource_terms:
        return False
    return actor_type in actor_types


def _citation_reference_count(analysis: MergedSectionAnalysis) -> int:
    total = sum(len(profile.citation_ids) for profile in analysis.document_profiles)
    for field_name in MERGED_FIELDS:
        total += sum(len(item.citation_ids) for item in getattr(analysis, field_name))
    return total


def _dedupe_key(value: str) -> str:
    normalized = normalize_for_quote_match(value).casefold()
    normalized = re.sub(r"[^a-z0-9]+", " ", normalized)
    return normalized.strip()


def _field_prefix(field_name: str) -> str:
    return {
        "actors": "actor",
        "resources": "resource",
        "actor_relationships": "actor_rel",
        "claims": "claim",
        "mechanisms": "mechanism",
        "mechanism_relationships": "mechanism_rel",
        "evidence": "evidence",
        "assumptions": "assumption",
        "risks": "risk",
        "metrics": "metric",
        "uncertainties": "uncertainty",
        "glossary_terms": "term",
    }[field_name]
