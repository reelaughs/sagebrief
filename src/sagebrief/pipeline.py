from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import MutableMapping, Any

from .chunking import build_page_chunks
from .models import Briefing, ExtractedDocument, TextChunk
from .pdf import extract_pdf_pages
from .validation import load_json, validate_briefing_payload


@dataclass(frozen=True)
class ExtractionPipelineResult:
    document: ExtractedDocument
    chunks: list[TextChunk]

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)


def extract_and_chunk_pdf(path: str | Path) -> tuple[ExtractedDocument, list[TextChunk]]:
    extracted = extract_pdf_pages(path)
    return extracted, build_page_chunks(extracted.pages)


def extract_upload_to_pipeline(data: bytes, *, filename: str) -> ExtractionPipelineResult:
    extracted = extract_pdf_pages(data, filename=filename)
    return ExtractionPipelineResult(document=extracted, chunks=build_page_chunks(extracted.pages))


def extract_path_to_pipeline(path: str | Path) -> ExtractionPipelineResult:
    extracted, chunks = extract_and_chunk_pdf(path)
    return ExtractionPipelineResult(document=extracted, chunks=chunks)


def store_extraction_state(
    session_state: MutableMapping[str, Any], result: ExtractionPipelineResult
) -> None:
    session_state["extracted_document"] = result.document
    session_state["document_chunks"] = result.chunks
    session_state["extraction_status"] = "ready_for_analysis"
    session_state["briefing"] = None


def load_validated_fixture(fixture_path: str | Path, pdf_path: str | Path) -> Briefing:
    extracted = extract_pdf_pages(pdf_path)
    return validate_briefing_payload(
        load_json(fixture_path),
        pages=extracted.pages,
        filename=extracted.filename,
        page_count=extracted.page_count,
    )


def run_provider_pipeline(*args, **kwargs) -> Briefing:
    raise NotImplementedError("Provider inference is not implemented in the deterministic local stage.")
