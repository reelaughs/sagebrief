from __future__ import annotations

from typing import Callable

import httpx
from openai import APIConnectionError, APITimeoutError

from ..config import Settings
from ..models import PageText, TextChunk
from .aiand import aiand_client
from .doubleword import (
    DoublewordTransportConfig,
    ExtractionJobResult,
    ProviderDeadlineExceeded,
    ProviderTransportError,
    StructuralDiagnostic,
    extract_section,
    sanitize_provider_error,
)


def map_sections_through_kimi(
    chunks: list[TextChunk],
    pages: list[PageText],
    settings: Settings,
    *,
    document_hash: str = "",
    json_mode: bool,
    max_attempts: int = 1,
    stop_on_first_failure: bool = True,
    allow_abstention_retry: bool = False,
    retry_chunk_ids: set[str] | None = None,
    progress_callback: Callable[[int, int, str, str], None] | None = None,
) -> list[ExtractionJobResult]:
    client = aiand_client(settings)
    transport_config = DoublewordTransportConfig(
        api_key=settings.aiand_api_key or "",
        base_url=settings.aiand_base_url or "",
        timeout_seconds=settings.request_timeout_seconds,
    )
    selected_chunks = [chunk for chunk in chunks if retry_chunk_ids is None or chunk.id in retry_chunk_ids]
    results: list[ExtractionJobResult] = []
    total = len(selected_chunks)
    for index, chunk in enumerate(selected_chunks, start=1):
        _emit(progress_callback, index, total, chunk.id, "starting")
        _emit(progress_callback, index, total, chunk.id, "waiting")
        try:
            result = extract_section(
                client,
                settings.aiand_model,
                chunk,
                pages,
                json_mode=json_mode,
                max_attempts=max_attempts,
                allow_abstention_retry=allow_abstention_retry,
                deadline_seconds=settings.request_timeout_seconds,
                transport_config=transport_config,
                document_hash=document_hash,
                provider_name="ai&",
                completion_max_tokens=settings.aiand_synthesis_max_completion_tokens,
                completion_token_parameter="max_completion_tokens",
            )
        except ProviderDeadlineExceeded as exc:
            result = _provider_failure(chunk, "provider_deadline_exceeded", "provider_deadline_exceeded", exc, json_mode)
        except (ProviderTransportError, APIConnectionError, APITimeoutError, httpx.TransportError) as exc:
            result = _provider_failure(chunk, "transport", "transport", exc, json_mode)
        except Exception as exc:
            result = _provider_failure(
                chunk,
                "internal_application_error",
                "internal_application_error",
                exc,
                json_mode,
            )
        results.append(result)
        _emit(progress_callback, index, total, chunk.id, "passed" if result.passed else "failed")
        if stop_on_first_failure and not result.passed:
            break
    return results


def _provider_failure(
    chunk: TextChunk,
    category: str,
    stage: str,
    exc: Exception,
    json_mode: bool,
) -> ExtractionJobResult:
    return ExtractionJobResult(
        chunk_id=chunk.id,
        extract=None,
        error=sanitize_provider_error(exc),
        failure_category=category,
        structural_diagnostic=StructuralDiagnostic(
            failure_stage=stage,
            json_mode_requested=json_mode,
            error=sanitize_provider_error(exc),
        ),
    )


def _emit(callback: Callable[..., None] | None, index: int, total: int, chunk_id: str, state: str) -> None:
    if callback is not None:
        callback(index, total, chunk_id, state)
