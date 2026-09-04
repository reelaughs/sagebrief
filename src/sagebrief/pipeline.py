from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, MutableMapping

from .config import Settings
from .integrations.doubleword import (
    SECTION_EXTRACT_PROMPT_VERSION,
    ExtractionJobResult,
    map_sections_through_doubleword,
    with_user_retry_count,
)
from .integrations.kimi_stage3 import map_sections_through_kimi
from .merge import merge_section_extracts
from .models import Briefing, ExtractedDocument, MergedSectionAnalysis, TextChunk
from .pdf import extract_pdf_pages
from .semantic_chunking import build_provider_semantic_chunks
from .validation import load_json, validate_briefing_payload


@dataclass(frozen=True)
class ExtractionPipelineResult:
    document: ExtractedDocument
    chunks: list[TextChunk]
    document_hash: str

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)


@dataclass(frozen=True)
class AnalysisPipelineResult:
    cache_key: str
    map_results: list[ExtractionJobResult]
    merged: MergedSectionAnalysis
    required_chunk_count: int

    @property
    def processed_chunk_count(self) -> int:
        return sum(1 for result in self.map_results if result.passed)

    @property
    def failed_chunk_ids(self) -> list[str]:
        return [result.chunk_id for result in self.map_results if not result.passed]

    @property
    def suspicious_empty_chunk_ids(self) -> list[str]:
        return [
            result.chunk_id
            for result in self.map_results
            if result.failure_category == "suspicious_empty_extraction"
        ]

    @property
    def ready_for_synthesis(self) -> bool:
        return self.processed_chunk_count == self.required_chunk_count and not self.failed_chunk_ids

    @property
    def analysis_status(self) -> str:
        if self.ready_for_synthesis:
            return "ready_for_synthesis"
        if self.suspicious_empty_chunk_ids:
            return "suspicious_empty_extraction"
        return "partial_failure"


def extract_and_chunk_pdf(path: str | Path) -> tuple[ExtractedDocument, list[TextChunk]]:
    extracted = extract_pdf_pages(path)
    return extracted, build_provider_semantic_chunks(extracted.pages)


def extract_upload_to_pipeline(data: bytes, *, filename: str) -> ExtractionPipelineResult:
    extracted = extract_pdf_pages(data, filename=filename)
    return ExtractionPipelineResult(
        document=extracted,
        chunks=build_provider_semantic_chunks(extracted.pages),
        document_hash=document_bytes_hash(data),
    )


def extract_path_to_pipeline(path: str | Path) -> ExtractionPipelineResult:
    path = Path(path)
    extracted, chunks = extract_and_chunk_pdf(path)
    return ExtractionPipelineResult(document=extracted, chunks=chunks, document_hash=document_bytes_hash(path.read_bytes()))


def store_extraction_state(
    session_state: MutableMapping[str, Any], result: ExtractionPipelineResult
) -> None:
    session_state["extracted_document"] = result.document
    session_state["document_chunks"] = result.chunks
    session_state["document_hash"] = result.document_hash
    session_state["required_chunk_count"] = len(result.chunks)
    session_state["extraction_status"] = "ready_for_analysis"
    session_state["briefing"] = None
    session_state["analysis_cache_key"] = None
    session_state["section_map_results"] = []
    session_state["merged_analysis"] = None
    session_state["analysis_result"] = None
    session_state["analysis_error"] = None
    session_state["analysis_status"] = None
    session_state["briefing_result"] = None
    session_state["synthesis_error"] = None
    session_state["synthesis_status"] = None
    session_state["synthesis_cache_key"] = None


def run_doubleword_analysis(
    *,
    document: ExtractedDocument,
    chunks: list[TextChunk],
    document_hash: str,
    settings: Settings,
    json_mode: bool = True,
    existing_results: list[ExtractionJobResult] | None = None,
    retry_chunk_ids: set[str] | None = None,
    max_attempts: int = 2,
    stop_on_first_failure: bool = False,
    allow_abstention_retry: bool = False,
    progress_callback: Callable[[int, int, str, str], None] | None = None,
    mapper: Callable[..., list[ExtractionJobResult]] = map_sections_through_doubleword,
) -> AnalysisPipelineResult:
    cache_key = analysis_cache_key(document_hash, settings.doubleword_model or "", SECTION_EXTRACT_PROMPT_VERSION)
    new_results = mapper(
        chunks,
        document.pages,
        settings,
        document_hash=document_hash,
        json_mode=json_mode,
        retry_chunk_ids=retry_chunk_ids,
        max_attempts=max_attempts,
        stop_on_first_failure=stop_on_first_failure,
        allow_abstention_retry=allow_abstention_retry,
        progress_callback=progress_callback,
    )
    map_results = _merge_retry_results(existing_results or [], new_results, retry_chunk_ids)
    passed_extracts = [result.extract for result in map_results if result.passed and result.extract is not None]
    failed_chunk_ids = [result.chunk_id for result in map_results if not result.passed]
    merged = merge_section_extracts(
        passed_extracts,
        prompt_version=SECTION_EXTRACT_PROMPT_VERSION,
        model=settings.doubleword_model or "",
        document_hash=document_hash,
        failed_chunks=failed_chunk_ids,
    )
    return AnalysisPipelineResult(
        cache_key=cache_key,
        map_results=map_results,
        merged=merged,
        required_chunk_count=len(chunks),
    )


def run_core_analysis(
    *,
    document: ExtractedDocument,
    chunks: list[TextChunk],
    document_hash: str,
    settings: Settings,
    json_mode: bool = True,
    existing_results: list[ExtractionJobResult] | None = None,
    retry_chunk_ids: set[str] | None = None,
    max_attempts: int = 1,
    stop_on_first_failure: bool = True,
    allow_abstention_retry: bool = False,
    progress_callback: Callable[[int, int, str, str], None] | None = None,
    mapper: Callable[..., list[ExtractionJobResult]] | None = None,
) -> AnalysisPipelineResult:
    provider = settings.stage3_provider
    selected_mapper = mapper or (map_sections_through_doubleword if provider == "doubleword" else map_sections_through_kimi)
    model_id = settings.doubleword_model or "" if provider == "doubleword" else settings.aiand_model
    cache_key = analysis_cache_key(document_hash, model_id, SECTION_EXTRACT_PROMPT_VERSION)
    new_results = selected_mapper(
        chunks,
        document.pages,
        settings,
        document_hash=document_hash,
        json_mode=json_mode,
        retry_chunk_ids=retry_chunk_ids,
        max_attempts=max_attempts,
        stop_on_first_failure=stop_on_first_failure,
        allow_abstention_retry=allow_abstention_retry,
        progress_callback=progress_callback,
    )
    map_results = _merge_retry_results(existing_results or [], new_results, retry_chunk_ids)
    passed_extracts = [result.extract for result in map_results if result.passed and result.extract is not None]
    failed_chunk_ids = [result.chunk_id for result in map_results if not result.passed]
    merged = merge_section_extracts(
        passed_extracts,
        prompt_version=SECTION_EXTRACT_PROMPT_VERSION,
        model=model_id,
        document_hash=document_hash,
        failed_chunks=failed_chunk_ids,
    )
    return AnalysisPipelineResult(
        cache_key=cache_key,
        map_results=map_results,
        merged=merged,
        required_chunk_count=len(chunks),
    )


def cached_analysis_result(
    session_state: MutableMapping[str, Any],
    *,
    cache_key: str,
) -> AnalysisPipelineResult | None:
    if session_state.get("analysis_cache_key") != cache_key:
        return None
    merged = session_state.get("merged_analysis")
    map_results = session_state.get("section_map_results") or []
    if merged is None or not map_results:
        return None
    return AnalysisPipelineResult(
        cache_key=cache_key,
        map_results=map_results,
        merged=merged,
        required_chunk_count=int(session_state.get("required_chunk_count") or len(map_results)),
    )


def store_analysis_state(
    session_state: MutableMapping[str, Any], result: AnalysisPipelineResult
) -> None:
    session_state["analysis_result"] = result
    session_state["analysis_error"] = None
    session_state["analysis_cache_key"] = result.cache_key
    session_state["section_map_results"] = result.map_results
    session_state["merged_analysis"] = result.merged
    session_state["required_chunk_count"] = result.required_chunk_count
    session_state["analysis_status"] = result.analysis_status
    session_state["briefing"] = None
    session_state["briefing_result"] = None
    session_state["synthesis_status"] = None
    session_state["synthesis_error"] = None
    session_state["synthesis_cache_key"] = None


def store_briefing_state(
    session_state: MutableMapping[str, Any],
    briefing: Briefing,
    *,
    cache_key: str | None = None,
) -> None:
    session_state["briefing"] = briefing
    session_state["briefing_result"] = briefing
    session_state["synthesis_status"] = "passed"
    session_state["synthesis_error"] = None
    if cache_key is not None:
        session_state["synthesis_cache_key"] = cache_key


def analysis_cache_key(document_hash: str, model: str, prompt_version: str) -> str:
    raw = f"{document_hash}:{model}:{prompt_version}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def analysis_display_state(
    *,
    passed_count: int,
    required_count: int,
    partial_failure: bool,
    analysis_status: str | None = None,
) -> dict[str, str]:
    if analysis_status == "suspicious_empty_extraction":
        return {
            "tone": "warning",
            "message": "Suspicious empty extraction",
            "status": f"{passed_count} of {required_count} sections passed",
            "readiness": "Not ready for synthesis",
        }
    if partial_failure:
        return {
            "tone": "warning",
            "message": "Section extraction partially completed",
            "status": f"{passed_count} of {required_count} sections passed",
            "readiness": "Not ready for synthesis",
        }
    return {
        "tone": "success",
        "message": "Section extraction complete",
        "status": "Ready for synthesis",
        "readiness": "Ready for synthesis",
    }


def document_bytes_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _merge_retry_results(
    existing_results: list[ExtractionJobResult],
    new_results: list[ExtractionJobResult],
    retry_chunk_ids: set[str] | None,
) -> list[ExtractionJobResult]:
    if retry_chunk_ids is None:
        return new_results
    by_chunk = {result.chunk_id: result for result in existing_results}
    for result in new_results:
        previous = by_chunk.get(result.chunk_id)
        previous_user_retries = previous.user_retry_count if previous else 0
        by_chunk[result.chunk_id] = with_user_retry_count(result, previous_user_retries + 1)
    return [by_chunk[chunk_id] for chunk_id in sorted(by_chunk)]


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
