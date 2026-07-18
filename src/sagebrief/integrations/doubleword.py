from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Literal

import httpx
from openai import BadRequestError, OpenAI

from ..config import Settings
from ..models import SectionExtract, TextChunk
from .aiand import ModelUnavailableError, ProviderConfigError


EXTRACTION_TASKS: tuple[tuple[str, str], ...] = (
    (
        "actors_roles",
        "Extract stablecoin actors and roles, including issuers, custodians, market makers, users, "
        "regulators, and other document-supported actors.",
    ),
    (
        "claims_evidence_metrics",
        "Extract central claims, evidence quotes, metrics, definitions, values, and methodology statements.",
    ),
    (
        "processes_mechanisms",
        "Extract processes and mechanisms such as reserve structure, minting, issuance, circulation, "
        "redemption, peg support, liquidity, and depeg paths.",
    ),
    (
        "assumptions_risks_uncertainties",
        "Extract explicit assumptions, inferred assumptions, uncertainties, risks, trade-offs, and mitigations.",
    ),
)


@dataclass(frozen=True)
class ExtractionJobResult:
    task: str
    chunk_id: str
    extract: SectionExtract | None
    error: str | None = None


def list_doubleword_models(settings: Settings) -> list[str]:
    if not settings.doubleword_api_key:
        raise ProviderConfigError("DOUBLEWORD_API_KEY is required for model preflight.")
    if not settings.doubleword_base_url:
        raise ProviderConfigError("DOUBLEWORD_BASE_URL is required for model preflight.")

    url = settings.doubleword_base_url.rstrip("/") + "/models"
    headers = {"Authorization": f"Bearer {settings.doubleword_api_key}"}
    with httpx.Client(timeout=settings.request_timeout_seconds) as client:
        response = client.get(url, headers=headers)
        response.raise_for_status()
    data = response.json()
    return sorted(item["id"] for item in data.get("data", []) if "id" in item)


def list_doubleword_models_openai(settings: Settings) -> list[str]:
    client = doubleword_client_from_env(settings)
    return sorted(model.id for model in client.models.list().data if getattr(model, "id", None))


def doubleword_client_from_env(settings: Settings) -> OpenAI:
    if not settings.doubleword_api_key:
        raise ProviderConfigError("DOUBLEWORD_API_KEY is required.")
    if not settings.doubleword_base_url:
        raise ProviderConfigError("DOUBLEWORD_BASE_URL is required.")
    return OpenAI(
        api_key=settings.doubleword_api_key,
        base_url=settings.doubleword_base_url,
        timeout=settings.request_timeout_seconds,
    )


def confirm_doubleword_model(settings: Settings) -> tuple[bool, list[str], str | None]:
    try:
        model_ids = list_doubleword_models_openai(settings)
    except Exception as exc:
        return False, [], str(exc)
    if settings.doubleword_model not in model_ids:
        raise ModelUnavailableError(
            f"Configured Doubleword model is unavailable. Available model IDs: {', '.join(model_ids)}"
        )
    return True, model_ids, None


def smoke_doubleword_json_mode(settings: Settings) -> bool:
    client = doubleword_client_from_env(settings)
    payload = _chat_completion_content(
        client=client,
        model=settings.doubleword_model,
        messages=[
            {"role": "system", "content": "Return JSON only."},
            {"role": "user", "content": 'Return exactly {"ok": true}.'},
        ],
        response_format={"type": "json_object"},
        max_tokens=16,
    )
    return bool(json.loads(payload).get("ok"))


def smoke_doubleword_strict_json_prompt(settings: Settings) -> bool:
    client = doubleword_client_from_env(settings)
    payload = _chat_completion_content(
        client=client,
        model=settings.doubleword_model,
        messages=[
            {"role": "system", "content": "Return only a JSON object. Do not include prose."},
            {"role": "user", "content": 'Return exactly {"ok": true}.'},
        ],
        response_format=None,
        max_tokens=16,
    )
    return bool(json.loads(payload).get("ok"))


def map_sections_through_doubleword(
    chunks: list[TextChunk],
    settings: Settings,
    *,
    json_mode: bool,
    tasks: tuple[tuple[str, str], ...] = EXTRACTION_TASKS,
) -> list[ExtractionJobResult]:
    client = doubleword_client_from_env(settings)
    max_workers = max(1, min(settings.max_parallel_extractions, 4))
    jobs = [(chunk, task_name, task_instruction) for chunk in chunks for task_name, task_instruction in tasks]
    results: list[ExtractionJobResult] = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                extract_section,
                client,
                settings.doubleword_model,
                chunk,
                task_name,
                task_instruction,
                json_mode=json_mode,
            ): (chunk.id, task_name)
            for chunk, task_name, task_instruction in jobs
        }
        for future in as_completed(futures):
            chunk_id, task_name = futures[future]
            try:
                results.append(ExtractionJobResult(task=task_name, chunk_id=chunk_id, extract=future.result()))
            except Exception as exc:
                results.append(
                    ExtractionJobResult(task=task_name, chunk_id=chunk_id, extract=None, error=str(exc))
                )
    return results


def extract_section(
    client: OpenAI,
    model: str,
    chunk: TextChunk,
    task_name: str,
    task_instruction: str,
    *,
    json_mode: bool,
) -> SectionExtract:
    messages = build_section_extract_messages(chunk, task_name, task_instruction, strict_json_only=not json_mode)
    malformed_errors: list[str] = []

    for attempt in range(2):
        try:
            payload = _chat_completion_content(
                client=client,
                model=model,
                messages=messages,
                response_format={"type": "json_object"} if json_mode else None,
                max_tokens=900,
            )
            data = json.loads(payload)
            return SectionExtract.model_validate(data)
        except (json.JSONDecodeError, ValueError) as exc:
            malformed_errors.append(str(exc))
            if attempt == 0:
                messages = [
                    *messages,
                    {
                        "role": "user",
                        "content": (
                            "Your previous response was malformed or failed validation. "
                            "Return one valid SectionExtract JSON object only, with the original chunk_id and pages."
                        ),
                    },
                ]
                continue
            raise ValueError("; ".join(malformed_errors)) from exc
        except BadRequestError:
            if json_mode:
                return extract_section(
                    client,
                    model,
                    chunk,
                    task_name,
                    task_instruction,
                    json_mode=False,
                )
            raise

    raise ValueError("unreachable extraction retry state")


def build_section_extract_messages(
    chunk: TextChunk,
    task_name: str,
    task_instruction: str,
    *,
    strict_json_only: bool,
) -> list[dict[str, str]]:
    json_mode_line = "Return a JSON object only." if strict_json_only else "Use JSON mode and return one object."
    return [
        {
            "role": "system",
            "content": (
                "Extract; do not synthesize or add outside knowledge. This MVP supports stablecoin documents "
                "only and always uses the stablecoin_system template. Preserve exact page markers. "
                "Quote the smallest sufficient source passage verbatim. Use not_stated instead of guessing. "
                f"{json_mode_line}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"Task: {task_name}\n"
                f"{task_instruction}\n\n"
                "Return an object matching this shape exactly. Arrays may be empty, but any candidate item "
                "must include page and exact source quote. Include document_profile when the chunk supports "
                "document purpose, document type, and broad structure; otherwise set it to null:\n"
                "{"
                '"chunk_id":"chunk_001","pages":[1],'
                '"document_profile":null,'
                '"actors":[],"claims":[],"mechanisms":[],"evidence":[],"assumptions":[],'
                '"risks":[],"metrics":[],"uncertainties":[],"glossary_terms":[]'
                "}\n\n"
                f"Use chunk_id {chunk.id!r} and pages {chunk.pages!r}.\n\n"
                f"Source chunk:\n{chunk.text}"
            ),
        },
    ]


def _chat_completion_content(
    *,
    client: OpenAI,
    model: str,
    messages: list[dict[str, str]],
    response_format: dict[str, str] | None,
    max_tokens: int,
) -> str:
    kwargs = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    if response_format is not None:
        kwargs["response_format"] = response_format
    response = client.chat.completions.create(**kwargs)
    return response.choices[0].message.content or ""
