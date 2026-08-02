from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from .chunking import chunk_page_text_map
from .models import PageText, SectionExtract, TextChunk, normalize_for_quote_match


REASON_CITED_PAGE_OUTSIDE_CHUNK = "cited page outside chunk"
REASON_EMPTY_QUOTATION = "empty quotation"
REASON_ELLIPSIS = "quotation contains ellipsis or truncation"
REASON_NORMALIZED_MATCH = "exact match failed but conservative normalized match passed"
REASON_LINE_WRAP_HYPHENATION = "probable line-wrap/hyphenation mismatch"
REASON_UNICODE_PUNCTUATION = "Unicode punctuation mismatch"
REASON_SUBSTANTIVE_MISMATCH = "substantive word mismatch or paraphrase"
REASON_NOT_PRESENT = "quotation not present on any supplied page"


@dataclass(frozen=True)
class CitationGroundingDiagnostic:
    citation_id: str
    cited_page: int
    quotation_length: int
    reason_code: str
    exact_match_passed: bool
    unicode_whitespace_match_passed: bool
    line_wrap_hyphenation_match_passed: bool
    typographic_punctuation_match_passed: bool


class SectionExtractValidationError(ValueError):
    """Raised when a provider SectionExtract is not grounded in supplied pages."""

    def __init__(self, failures: Iterable[CitationGroundingDiagnostic]):
        self.failures = tuple(failures)
        super().__init__(_format_failure_summary(self.failures))


def validate_section_extract(
    extract: SectionExtract,
    *,
    chunk: TextChunk,
    pages: Iterable[PageText],
) -> SectionExtract:
    errors: list[str] = []
    chunk_pages = set(chunk.pages)
    canonical_pages_by_number = {page.page: page.text for page in pages}
    pages_by_number = chunk_page_text_map(chunk)
    failures: list[CitationGroundingDiagnostic] = []

    if extract.chunk_id != chunk.id:
        errors.append("chunk_id does not match requested chunk")
    if set(extract.pages) != chunk_pages:
        errors.append("returned pages do not match requested chunk pages")
    if set(pages_by_number) != chunk_pages:
        errors.append("chunk text page markers do not match requested chunk pages")
    for page, chunk_page_text in pages_by_number.items():
        if chunk_page_text not in canonical_pages_by_number.get(page, ""):
            errors.append("validator chunk text does not match canonical page text")

    for citation_id, item_type, item in _source_items(extract):
        if item.page not in chunk_pages:
            failures.append(
                CitationGroundingDiagnostic(
                    citation_id=citation_id,
                    cited_page=item.page,
                    quotation_length=len(getattr(item, "quote", "") or ""),
                    reason_code=REASON_CITED_PAGE_OUTSIDE_CHUNK,
                    exact_match_passed=False,
                    unicode_whitespace_match_passed=False,
                    line_wrap_hyphenation_match_passed=False,
                    typographic_punctuation_match_passed=False,
                )
            )
            continue
        page_text = pages_by_number.get(item.page, "")
        diagnostic = classify_quote_grounding(
            citation_id=citation_id,
            cited_page=item.page,
            quote=item.quote,
            cited_page_text=page_text,
            supplied_pages=pages_by_number,
        )
        if not citation_grounding_passed(diagnostic):
            failures.append(diagnostic)

    if errors:
        raise ValueError("; ".join(errors[:5]))
    if failures:
        raise SectionExtractValidationError(failures)
    return extract


def citation_validation_status(extract: SectionExtract | None, error: str | None) -> str:
    if extract is None:
        return "failed"
    if error:
        return "failed"
    return "passed"


def classify_quote_grounding(
    *,
    citation_id: str,
    cited_page: int,
    quote: str,
    cited_page_text: str,
    supplied_pages: dict[int, str],
) -> CitationGroundingDiagnostic:
    exact = _quote_found_exact(quote, cited_page_text)
    unicode_whitespace = _quote_found_unicode_whitespace(quote, cited_page_text)
    line_wrap = _quote_found_line_wrap_hyphenation(quote, cited_page_text)
    punctuation = _quote_found_typographic_punctuation(quote, cited_page_text)
    reason = ""

    if not quote or not quote.strip():
        reason = REASON_EMPTY_QUOTATION
    elif _contains_ellipsis(quote):
        reason = REASON_ELLIPSIS
    elif exact:
        reason = ""
    elif unicode_whitespace:
        reason = REASON_NORMALIZED_MATCH
    elif line_wrap:
        reason = REASON_LINE_WRAP_HYPHENATION
    elif punctuation:
        reason = REASON_UNICODE_PUNCTUATION
    elif _quote_found_on_any_supplied_page(quote, supplied_pages):
        reason = REASON_SUBSTANTIVE_MISMATCH
    elif _has_substantive_overlap(quote, cited_page_text):
        reason = REASON_SUBSTANTIVE_MISMATCH
    else:
        reason = REASON_NOT_PRESENT

    return CitationGroundingDiagnostic(
        citation_id=citation_id,
        cited_page=cited_page,
        quotation_length=len(quote or ""),
        reason_code=reason,
        exact_match_passed=exact,
        unicode_whitespace_match_passed=unicode_whitespace,
        line_wrap_hyphenation_match_passed=line_wrap,
        typographic_punctuation_match_passed=punctuation,
    )


def citation_grounding_passed(diagnostic: CitationGroundingDiagnostic) -> bool:
    if diagnostic.reason_code in {REASON_EMPTY_QUOTATION, REASON_ELLIPSIS}:
        return False
    return (
        diagnostic.exact_match_passed
        or diagnostic.unicode_whitespace_match_passed
        or diagnostic.line_wrap_hyphenation_match_passed
        or diagnostic.typographic_punctuation_match_passed
    )


def _source_items(extract: SectionExtract) -> Iterator[tuple[str, str, object]]:
    counters: dict[str, int] = {}

    def next_id(item_type: str) -> str:
        counters[item_type] = counters.get(item_type, 0) + 1
        return f"{item_type}[{counters[item_type]}]"

    if extract.document_profile is not None:
        yield next_id("document_profile"), "document_profile", extract.document_profile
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
            yield next_id(field_name), field_name, item


def _format_failure_summary(failures: tuple[CitationGroundingDiagnostic, ...]) -> str:
    parts = [
        (
            f"{failure.citation_id} quotation grounding failed on page {failure.cited_page}: "
            f"{failure.reason_code}"
        )
        for failure in failures[:5]
    ]
    return "; ".join(parts)


def _quote_found(quote: str, page_text: str) -> bool:
    return _quote_found_typographic_punctuation(quote, page_text)


def _quote_found_exact(quote: str, page_text: str) -> bool:
    return bool(quote) and quote in page_text


def _quote_found_unicode_whitespace(quote: str, page_text: str) -> bool:
    normalized_quote = _normalize_unicode_whitespace(quote)
    normalized_page = _normalize_unicode_whitespace(page_text)
    return bool(normalized_quote) and normalized_quote in normalized_page


def _quote_found_line_wrap_hyphenation(quote: str, page_text: str) -> bool:
    normalized_quote = _normalize_line_wrap_hyphenation(quote)
    normalized_page = _normalize_line_wrap_hyphenation(page_text)
    return bool(normalized_quote) and normalized_quote in normalized_page


def _quote_found_typographic_punctuation(quote: str, page_text: str) -> bool:
    normalized_quote = _normalize_typographic_punctuation(quote)
    normalized_page = _normalize_typographic_punctuation(page_text)
    return bool(normalized_quote) and normalized_quote in normalized_page


def _quote_found_on_any_supplied_page(quote: str, supplied_pages: dict[int, str]) -> bool:
    return any(_quote_found(quote, page_text) for page_text in supplied_pages.values())


def _normalize_unicode_whitespace(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value or "")
    normalized = normalized.replace("\u00a0", " ").replace("\u202f", " ").replace("\u00ad", "")
    return re.sub(r"\s+", " ", normalized).strip()


def _normalize_line_wrap_hyphenation(value: str) -> str:
    normalized = _normalize_unicode_whitespace(value)
    return re.sub(r"(?<=\w)-\s+(?=\w)", "", normalized)


def _normalize_typographic_punctuation(value: str) -> str:
    normalized = _normalize_line_wrap_hyphenation(value)
    translation = str.maketrans(
        {
            "\u2018": "'",
            "\u2019": "'",
            "\u201a": "'",
            "\u201b": "'",
            "\u201c": '"',
            "\u201d": '"',
            "\u201e": '"',
            "\u201f": '"',
            "\u2010": "-",
            "\u2011": "-",
            "\u2012": "-",
            "\u2013": "-",
            "\u2014": "-",
            "\u2212": "-",
        }
    )
    return normalized.translate(translation)


def _contains_ellipsis(value: str) -> bool:
    return "..." in value or "\u2026" in value


def _has_substantive_overlap(quote: str, page_text: str) -> bool:
    quote_words = _substantive_words(quote)
    if not quote_words:
        return False
    page_words = set(_substantive_words(page_text))
    present = sum(1 for word in quote_words if word in page_words)
    return present >= max(2, int(len(quote_words) * 0.6))


def _substantive_words(value: str) -> list[str]:
    normalized = normalize_for_quote_match(_normalize_typographic_punctuation(value)).casefold()
    return [word for word in re.findall(r"[a-z0-9]{3,}", normalized)]
