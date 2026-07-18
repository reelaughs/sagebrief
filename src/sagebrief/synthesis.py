from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .config import Settings
from .integrations.aiand import kimi_json_completion, parse_json_object
from .models import Briefing, ExtractedDocument, MergedSectionAnalysis
from .validation import validate_briefing_payload


@dataclass(frozen=True)
class SynthesisResult:
    briefing: Briefing
    repair_used: bool = False


def synthesize_briefing_with_kimi(
    *,
    document: ExtractedDocument,
    merged: MergedSectionAnalysis,
    settings: Settings,
    schema_path: Path,
    completion: Callable[..., str] = kimi_json_completion,
) -> SynthesisResult:
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    messages = _messages(document=document, merged=merged, schema=schema)
    payload = completion(settings, messages=messages, response_format={"type": "json_object"})
    try:
        briefing = _validate(payload, document=document)
        return SynthesisResult(briefing=briefing, repair_used=False)
    except Exception as first_error:
        repair_messages = [
            *messages,
            {
                "role": "user",
                "content": (
                    "Your previous JSON did not validate. Return one corrected JSON object only. "
                    "Preserve exact quotations from the supplied page text. Validation summary: "
                    + _sanitize_error(first_error)
                ),
            },
        ]
        repaired = completion(settings, messages=repair_messages, response_format={"type": "json_object"})
        briefing = _validate(repaired, document=document)
        return SynthesisResult(briefing=briefing, repair_used=True)


def _validate(payload: str, *, document: ExtractedDocument) -> Briefing:
    data = parse_json_object(payload)
    return validate_briefing_payload(
        data,
        pages=document.pages,
        filename=document.filename,
        page_count=document.page_count,
    )


def _messages(*, document: ExtractedDocument, merged: MergedSectionAnalysis, schema: dict) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You produce final SageBrief JSON for a stablecoin document. Use only supplied material. "
                "Do not use outside knowledge. Return JSON only. Every citation must use a PDF page number "
                "and a short exact quotation from the supplied page text. Produce exactly five discussion "
                "questions. The Doubleword map is partial; use the full page text as fallback context."
            ),
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "strict_schema": schema,
                    "document": {
                        "filename": document.filename,
                        "page_count": document.page_count,
                        "pages": [
                            {"page": page.page, "text": page.text}
                            for page in document.pages
                        ],
                    },
                    "validated_partial_doubleword_merge": merged.model_dump(mode="json"),
                    "developer_diagnostics": {
                        "doubleword_status": "partial",
                        "failed_chunks": merged.failed_chunks,
                        "require_validation_warnings": [
                            "Doubleword processed only part of the document; final synthesis used canonical page text fallback."
                        ],
                    },
                },
                ensure_ascii=False,
            ),
        },
    ]


def _sanitize_error(exc: Exception) -> str:
    text = f"{type(exc).__name__}: {exc}".replace("\n", " ")
    return text[:600]
