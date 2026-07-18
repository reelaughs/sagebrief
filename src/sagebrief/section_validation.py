from __future__ import annotations

from collections.abc import Iterable, Iterator

from .models import PageText, SectionExtract, TextChunk, normalize_for_quote_match


class SectionExtractValidationError(ValueError):
    """Raised when a provider SectionExtract is not grounded in supplied pages."""


def validate_section_extract(
    extract: SectionExtract,
    *,
    chunk: TextChunk,
    pages: Iterable[PageText],
) -> SectionExtract:
    errors: list[str] = []
    chunk_pages = set(chunk.pages)
    pages_by_number = {page.page: page.text for page in pages}

    if extract.chunk_id != chunk.id:
        errors.append("chunk_id does not match requested chunk")
    if set(extract.pages) != chunk_pages:
        errors.append("returned pages do not match requested chunk pages")

    for item_type, item in _source_items(extract):
        if item.page not in chunk_pages:
            errors.append(f"{item_type} cites a page outside the requested chunk")
            continue
        page_text = pages_by_number.get(item.page, "")
        if not _quote_found(item.quote, page_text):
            errors.append(f"{item_type} quotation was not found on cited page {item.page}")

    if errors:
        raise SectionExtractValidationError("; ".join(errors[:5]))
    return extract


def citation_validation_status(extract: SectionExtract | None, error: str | None) -> str:
    if extract is None:
        return "failed"
    if error:
        return "failed"
    return "passed"


def _source_items(extract: SectionExtract) -> Iterator[tuple[str, object]]:
    if extract.document_profile is not None:
        yield "document_profile", extract.document_profile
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
        for item in getattr(extract, field_name):
            yield field_name, item


def _quote_found(quote: str, page_text: str) -> bool:
    normalized_quote = normalize_for_quote_match(quote)
    normalized_page = normalize_for_quote_match(page_text)
    return bool(normalized_quote) and normalized_quote in normalized_page
