from __future__ import annotations

from pathlib import Path

from .chunking import build_page_chunks
from .models import Briefing, ExtractedDocument, TextChunk
from .pdf import extract_pdf_pages
from .validation import load_json, validate_briefing_payload


def extract_and_chunk_pdf(path: str | Path) -> tuple[ExtractedDocument, list[TextChunk]]:
    extracted = extract_pdf_pages(path)
    return extracted, build_page_chunks(extracted.pages)


def load_validated_fixture(fixture_path: str | Path, pdf_path: str | Path) -> Briefing:
    extracted = extract_pdf_pages(pdf_path)
    return validate_briefing_payload(
        load_json(fixture_path),
        pages=extracted.pages,
        filename=extracted.filename,
        page_count=extracted.page_count,
    )


def run_provider_pipeline(*args, **kwargs) -> Briefing:
    raise NotImplementedError("Provider inference starts in Stage 2 after model preflight passes.")
