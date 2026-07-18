from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from typing import Callable, Literal

import httpx
from openai import BadRequestError, OpenAI
from pydantic import ValidationError

from ..config import Settings
from ..models import PageText, SectionExtract, TextChunk
from ..section_validation import SectionExtractValidationError, validate_section_extract
from .aiand import ModelUnavailableError, ProviderConfigError


SECTION_EXTRACT_PROMPT_VERSION = "stablecoin_section_extract_v1"
SECTION_EXTRACT_MAX_TOKENS = 5000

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
class SchemaValidationIssue:
    path: str
    issue: str
    expected_type: str
    received_type: str


@dataclass(frozen=True)
class ExtractionJobResult:
    chunk_id: str
    extract: SectionExtract | None
    error: str | None = None
    automatic_retry_count: int = 0
    user_retry_count: int = 0
    response_schema_validation_passed: bool = False
    citation_validation_passed: bool = False
    failure_category: str | None = None
    schema_validation_issues: tuple[SchemaValidationIssue, ...] = ()
    task: str = "section_extract"

    @property
    def passed(self) -> bool:
        return (
            self.extract is not None
            and self.error is None
            and self.response_schema_validation_passed
            and self.citation_validation_passed
        )

    @property
    def retry_count(self) -> int:
        return self.automatic_retry_count + self.user_retry_count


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
    pages: list[PageText],
    settings: Settings,
    *,
    json_mode: bool,
    retry_chunk_ids: set[str] | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> list[ExtractionJobResult]:
    client = doubleword_client_from_env(settings)
    max_workers = max(1, min(settings.max_parallel_extractions, 4))
    selected_chunks = [chunk for chunk in chunks if retry_chunk_ids is None or chunk.id in retry_chunk_ids]
    results: list[ExtractionJobResult] = []
    completed = 0

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                extract_section,
                client,
                settings.doubleword_model,
                chunk,
                pages,
                json_mode=json_mode,
            ): chunk.id
            for chunk in selected_chunks
        }
        for future in as_completed(futures):
            chunk_id = futures[future]
            completed += 1
            if progress_callback is not None:
                progress_callback(completed, len(selected_chunks), chunk_id)
            try:
                results.append(future.result())
            except Exception as exc:
                results.append(
                    ExtractionJobResult(
                        chunk_id=chunk_id,
                        extract=None,
                        error=sanitize_provider_error(exc),
                        failure_category="provider_error",
                    )
                )
    chunk_order = {chunk.id: index for index, chunk in enumerate(chunks)}
    return sorted(results, key=lambda result: chunk_order.get(result.chunk_id, 999_999))


def extract_section(
    client: OpenAI,
    model: str,
    chunk: TextChunk,
    pages: list[PageText],
    *,
    json_mode: bool,
) -> ExtractionJobResult:
    messages = build_section_extract_messages(chunk, strict_json_only=not json_mode)
    validation_errors: list[str] = []

    for attempt in range(2):
        try:
            payload = _chat_completion_content(
                client=client,
                model=model,
                messages=messages,
                response_format={"type": "json_object"} if json_mode else None,
                max_tokens=SECTION_EXTRACT_MAX_TOKENS,
            )
            data = json.loads(payload)
            extract = SectionExtract.model_validate(data)
            validate_section_extract(extract, chunk=chunk, pages=pages)
            return ExtractionJobResult(
                chunk_id=chunk.id,
                extract=extract,
                automatic_retry_count=attempt,
                response_schema_validation_passed=True,
                citation_validation_passed=True,
            )
        except json.JSONDecodeError as exc:
            validation_errors.append("malformed JSON")
            if attempt == 0:
                messages = _retry_messages(messages, "The previous response was not valid JSON.")
                continue
            return ExtractionJobResult(
                chunk_id=chunk.id,
                extract=None,
                error="malformed JSON",
                automatic_retry_count=attempt,
                failure_category="malformed_json",
            )
        except ValidationError as exc:
            validation_errors.append("response schema validation failed")
            schema_issues = _schema_validation_issues(exc)
            if attempt == 0:
                messages = _retry_messages(messages, "The previous response failed the SectionExtract schema.")
                continue
            return ExtractionJobResult(
                chunk_id=chunk.id,
                extract=None,
                error="response schema validation failed",
                automatic_retry_count=attempt,
                response_schema_validation_passed=False,
                citation_validation_passed=False,
                failure_category="response_schema",
                schema_validation_issues=schema_issues,
            )
        except SectionExtractValidationError as exc:
            validation_errors.append(str(exc))
            if attempt == 0:
                messages = _retry_messages(
                    messages,
                    "The previous response failed citation validation: " + str(exc),
                )
                continue
            return ExtractionJobResult(
                chunk_id=chunk.id,
                extract=None,
                error=str(exc),
                automatic_retry_count=attempt,
                response_schema_validation_passed=True,
                citation_validation_passed=False,
                failure_category="citation_validation",
            )
        except BadRequestError:
            if json_mode:
                return extract_section(
                    client,
                    model,
                    chunk,
                    pages,
                    json_mode=False,
                )
            raise

    raise ValueError("unreachable extraction retry state")


def build_section_extract_messages(
    chunk: TextChunk,
    *,
    strict_json_only: bool,
) -> list[dict[str, str]]:
    json_mode_line = "Return a JSON object only." if strict_json_only else "Use JSON mode and return one object."
    return [
        {
            "role": "system",
            "content": (
                "You are SageBrief's stablecoin section extractor. Extract only from the supplied text. "
                "Do not use outside knowledge. Omit anything unsupported by the supplied text. "
                "Do not generate discussion questions. Preserve exact page-marker grounding. "
                "Every important item must include its cited page and a short verbatim quote from that page. "
                "Use not_stated instead of guessing when a requested detail is absent. "
                "Keep the JSON compact: prefer the most important supported items and return no more than "
                "eight items in any one array. "
                f"{json_mode_line}"
            ),
        },
        {
            "role": "user",
            "content": (
                f"Prompt version: {SECTION_EXTRACT_PROMPT_VERSION}\n"
                f"Chunk ID: {chunk.id}\n"
                f"Chunk pages: {chunk.pages!r}\n\n"
                "Extract document profile, actors and roles, actor/resource relationships, claims, "
                "mechanism steps and directed relationships, assumptions, evidence, risks and trade-offs, "
                "metrics and definitions, uncertainties, glossary terms, supporting quotations, and page numbers.\n\n"
                "Return an object matching this shape exactly. Arrays may be empty, but any candidate item "
                "must include page and exact source quote. page values must be one of the supplied chunk pages. "
                "Do not include fields that are not shown in these examples. Candidate object examples: "
                'actors [{"name":"","actor_type":"","role":"","page":1,"quote":""}], '
                'resources [{"name":"","entity_type":"","description":"","page":1,"quote":""}], '
                'actor_relationships [{"source":"","target":"","relationship":"","page":1,"quote":""}], '
                'claims [{"statement":"","claim_type":"","page":1,"quote":""}], '
                'mechanisms [{"label":"","relation":"","page":1,"quote":""}], '
                'mechanism_relationships [{"source":"","target":"","relationship":"","page":1,"quote":""}], '
                'evidence [{"page":1,"quote":""}], '
                'assumptions [{"statement":"","page":1,"quote":""}], '
                'risks [{"title":"","description":"","trade_off":null,"page":1,"quote":""}], '
                'metrics [{"name":"","definition":"","value":null,"unit":null,"page":1,"quote":""}], '
                'uncertainties [{"issue":"","why_uncertain":"","page":1,"quote":""}], '
                'glossary_terms [{"term":"","definition":"","page":1,"quote":""}]. '
                "Include document_profile when the chunk supports document purpose, document type, and broad "
                "structure; otherwise set it to null:\n"
                "{"
                '"chunk_id":"chunk_001","pages":[1],'
                '"document_profile":null,'
                '"actors":[],"resources":[],"actor_relationships":[],"claims":[],"mechanisms":[],'
                '"mechanism_relationships":[],"evidence":[],"assumptions":[],'
                '"risks":[],"metrics":[],"uncertainties":[],"glossary_terms":[]'
                "}\n\n"
                f"Use chunk_id {chunk.id!r} and pages {chunk.pages!r}.\n\n"
                f"Source chunk:\n{chunk.text}"
            ),
        },
    ]


def sanitize_provider_error(exc: Exception) -> str:
    text = f"{type(exc).__name__}: {exc}"
    text = text.replace("\n", " ")
    if len(text) > 300:
        text = text[:297] + "..."
    return text


def with_user_retry_count(result: ExtractionJobResult, user_retry_count: int) -> ExtractionJobResult:
    return replace(result, user_retry_count=user_retry_count)


def _schema_validation_issues(exc: ValidationError) -> tuple[SchemaValidationIssue, ...]:
    return tuple(_schema_issue_from_error(error) for error in exc.errors())


def _schema_issue_from_error(error: dict) -> SchemaValidationIssue:
    path = ".".join(str(part) for part in error.get("loc", ())) or "<root>"
    issue_type = str(error.get("type", "validation_error"))
    return SchemaValidationIssue(
        path=path,
        issue=_schema_issue_label(issue_type),
        expected_type=_expected_json_type(issue_type),
        received_type=_received_json_type(error),
    )


def _schema_issue_label(issue_type: str) -> str:
    if issue_type == "missing":
        return "missing field"
    if issue_type == "extra_forbidden":
        return "extra field"
    return issue_type.replace("_", " ")


def _expected_json_type(issue_type: str) -> str:
    if issue_type == "missing":
        return "required field"
    if issue_type == "extra_forbidden":
        return "field not allowed"
    if issue_type.startswith("string"):
        return "string"
    if issue_type.startswith("int"):
        return "integer"
    if issue_type.startswith("float"):
        return "number"
    if issue_type.startswith("bool"):
        return "boolean"
    if issue_type.startswith("list"):
        return "array"
    if issue_type.startswith("dict") or issue_type.startswith("model"):
        return "object"
    if issue_type.startswith("literal"):
        return "one of allowed literals"
    return "valid JSON value"


def _received_json_type(error: dict) -> str:
    if error.get("type") == "missing":
        return "missing"
    value = error.get("input", None)
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, str):
        return "string"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _retry_messages(messages: list[dict[str, str]], feedback: str) -> list[dict[str, str]]:
    return [
        *messages,
        {
            "role": "user",
            "content": (
                feedback
                + " Return one valid SectionExtract JSON object only, with the original chunk_id and pages. "
                "Do not include prose. Do not include unsupported items."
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
