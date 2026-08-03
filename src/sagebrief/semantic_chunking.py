from __future__ import annotations

import json
from dataclasses import dataclass

from .chunking import build_page_chunks, is_metadata_only_page
from .evidence_registry import build_evidence_registry
from .models import PageText, TextChunk


MAX_PROVIDER_REGISTRY_TOKENS = 2_400
MAX_PROVIDER_EVIDENCE_PASSAGES = 48


@dataclass(frozen=True)
class ProviderRequestEstimate:
    registry_chars: int
    registry_token_estimate: int
    evidence_passage_count: int

    @property
    def within_budget(self) -> bool:
        return (
            self.registry_token_estimate <= MAX_PROVIDER_REGISTRY_TOKENS
            and self.evidence_passage_count <= MAX_PROVIDER_EVIDENCE_PASSAGES
        )


def build_provider_semantic_chunks(pages: list[PageText]) -> list[TextChunk]:
    semantic_pages = [page for page in pages if not is_metadata_only_page(page)]
    if not semantic_pages:
        return build_page_chunks(pages)

    chunks: list[TextChunk] = []
    current_pages: list[PageText] = []

    def flush() -> None:
        nonlocal current_pages
        if not current_pages:
            return
        chunks.extend(_chunks_for_page_group(current_pages))
        current_pages = []

    for page in semantic_pages:
        if not current_pages:
            current_pages = [page]
            continue
        candidate_pages = [*current_pages, page]
        candidate_chunk = build_page_chunks(candidate_pages)[0]
        if provider_request_estimate(candidate_chunk).within_budget:
            current_pages = candidate_pages
        else:
            flush()
            current_pages = [page]
    flush()
    return _renumber_chunks(chunks)


def provider_request_estimate(chunk: TextChunk) -> ProviderRequestEstimate:
    registry = build_evidence_registry(chunk)
    serialized = json.dumps(
        [
            {
                "evidence_id": passage.evidence_id,
                "page": passage.page,
                "text": passage.text,
            }
            for passage in registry
        ],
        ensure_ascii=False,
    )
    return ProviderRequestEstimate(
        registry_chars=len(serialized),
        registry_token_estimate=max(1, len(serialized) // 4),
        evidence_passage_count=len(registry),
    )


def _chunks_for_page_group(pages: list[PageText]) -> list[TextChunk]:
    candidate_chunks = build_page_chunks(pages)
    if all(provider_request_estimate(chunk).within_budget for chunk in candidate_chunks):
        return candidate_chunks
    if len(pages) == 1:
        return _subdivide_oversized_page(pages[0])
    chunks: list[TextChunk] = []
    for page in pages:
        chunks.extend(_chunks_for_page_group([page]))
    return chunks


def _subdivide_oversized_page(page: PageText) -> list[TextChunk]:
    initial_chunk = build_page_chunks([page])[0]
    registry = build_evidence_registry(initial_chunk)
    groups: list[list[str]] = []
    current: list[str] = []

    for passage in registry:
        candidate = [*current, passage.text]
        candidate_chunk = _chunk_from_page_text(page.page, "\n\n".join(candidate), chunk_id="chunk_001")
        if current and not provider_request_estimate(candidate_chunk).within_budget:
            groups.append(current)
            current = [passage.text]
        else:
            current = candidate
    if current:
        groups.append(current)
    if not groups:
        return build_page_chunks([page])
    return [
        _chunk_from_page_text(page.page, "\n\n".join(group), chunk_id=f"chunk_{index:03d}")
        for index, group in enumerate(groups, start=1)
    ]


def _chunk_from_page_text(page_number: int, text: str, *, chunk_id: str) -> TextChunk:
    chunk_text = f"[[page {page_number}]]\n{text.strip()}"
    return TextChunk(id=chunk_id, pages=[page_number], text=chunk_text, char_count=len(chunk_text))


def _renumber_chunks(chunks: list[TextChunk]) -> list[TextChunk]:
    return [
        TextChunk(
            id=f"chunk_{index:03d}",
            pages=chunk.pages,
            text=chunk.text,
            char_count=chunk.char_count,
        )
        for index, chunk in enumerate(chunks, start=1)
    ]
