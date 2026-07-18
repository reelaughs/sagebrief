from __future__ import annotations

import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from typing import Any, Callable, Literal

import httpx
from openai import APIConnectionError, APITimeoutError, BadRequestError, OpenAI
from pydantic import ValidationError

from ..config import Settings
from ..models import PageText, SectionExtract, TextChunk
from ..section_validation import SectionExtractValidationError, validate_section_extract
from .aiand import ModelUnavailableError, ProviderConfigError


SECTION_EXTRACT_PROMPT_VERSION = "stablecoin_section_extract_v1"
SECTION_EXTRACT_MAX_TOKENS = 5000
TRANSPORT_RETRY_COUNT = 2
TRANSPORT_RETRY_BASE_SECONDS = 0.5

SECTION_LIST_FIELDS = (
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
)

KEY_ALIASES = {
    "chunkId": "chunk_id",
    "documentProfile": "document_profile",
    "actorRelationships": "actor_relationships",
    "mechanismRelationships": "mechanism_relationships",
    "glossaryTerms": "glossary_terms",
    "actorType": "actor_type",
    "entityType": "entity_type",
    "claimType": "claim_type",
    "tradeOff": "trade_off",
    "whyUncertain": "why_uncertain",
    "structureSummary": "structure_summary",
    "documentType": "document_type",
}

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
class JsonStructureEntry:
    path: str
    json_type: str
    keys: tuple[str, ...] = ()


@dataclass(frozen=True)
class StructuralDiagnostic:
    failure_stage: Literal[
        "transport",
        "json_parse",
        "schema",
        "citation",
        "internal_application_error",
        "none",
    ]
    top_level_keys: tuple[str, ...] = ()
    normalized_top_level_keys: tuple[str, ...] = ()
    fields: tuple[JsonStructureEntry, ...] = ()
    normalized_fields: tuple[JsonStructureEntry, ...] = ()
    schema_issues: tuple[SchemaValidationIssue, ...] = ()
    finish_reason: str | None = None
    json_mode_requested: bool = True
    error: str | None = None


@dataclass(frozen=True)
class ChatCompletionPayload:
    content: str
    finish_reason: str | None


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
    structural_diagnostic: StructuralDiagnostic | None = None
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


def response_schema_status(result: object) -> Literal["passed", "failed", "not run"]:
    if bool(getattr(result, "response_schema_validation_passed", False)):
        return "passed"
    category = getattr(result, "failure_category", None)
    if category in {"internal_application_error", "transport", "truncated_completion", "json_parse"}:
        return "not run"
    return "failed"


def citation_validation_status(result: object) -> Literal["passed", "failed", "not run"]:
    if bool(getattr(result, "citation_validation_passed", False)):
        return "passed"
    category = getattr(result, "failure_category", None)
    if category in {
        "internal_application_error",
        "transport",
        "truncated_completion",
        "json_parse",
        "response_schema",
    }:
        return "not run"
    return "failed"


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
    return bool(json.loads(payload.content).get("ok"))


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
    return bool(json.loads(payload.content).get("ok"))


def map_sections_through_doubleword(
    chunks: list[TextChunk],
    pages: list[PageText],
    settings: Settings,
    *,
    json_mode: bool,
    max_attempts: int = 2,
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
                max_attempts=max_attempts,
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
            except (APIConnectionError, APITimeoutError, httpx.TransportError) as exc:
                results.append(
                    ExtractionJobResult(
                        chunk_id=chunk_id,
                        extract=None,
                        error=sanitize_provider_error(exc),
                        failure_category="transport",
                        structural_diagnostic=StructuralDiagnostic(
                            failure_stage="transport",
                            json_mode_requested=json_mode,
                            error=sanitize_provider_error(exc),
                        ),
                    )
                )
            except Exception as exc:
                results.append(
                    ExtractionJobResult(
                        chunk_id=chunk_id,
                        extract=None,
                        error="internal application error: " + sanitize_provider_error(exc),
                        failure_category="internal_application_error",
                        structural_diagnostic=StructuralDiagnostic(
                            failure_stage="internal_application_error",
                            json_mode_requested=json_mode,
                            error=sanitize_provider_error(exc),
                        ),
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
    max_attempts: int = 2,
) -> ExtractionJobResult:
    messages = build_section_extract_messages(chunk, strict_json_only=not json_mode)

    for attempt in range(max(1, max_attempts)):
        raw_data: dict[str, Any] | None = None
        data: dict[str, Any] | None = None
        completion: ChatCompletionPayload | None = None
        try:
            completion = _chat_completion_content(
                client=client,
                model=model,
                messages=messages,
                response_format={"type": "json_object"} if json_mode else None,
                max_tokens=SECTION_EXTRACT_MAX_TOKENS,
            )
            if completion.finish_reason == "length":
                diagnostic = StructuralDiagnostic(
                    failure_stage="transport",
                    finish_reason=completion.finish_reason,
                    json_mode_requested=json_mode,
                    error="completion truncated before JSON parsing",
                )
                return ExtractionJobResult(
                    chunk_id=chunk.id,
                    extract=None,
                    error="completion truncated before JSON parsing",
                    automatic_retry_count=attempt,
                    failure_category="truncated_completion",
                    structural_diagnostic=diagnostic,
                )
            raw_data = parse_provider_json_object(completion.content)
            data = adapt_provider_section_payload(raw_data)
            diagnostic = structural_diagnostic(
                raw_data=raw_data,
                normalized_data=data,
                failure_stage="none",
                finish_reason=completion.finish_reason,
                json_mode_requested=json_mode,
            )
            extract = SectionExtract.model_validate(data)
            validate_section_extract(extract, chunk=chunk, pages=pages)
            return ExtractionJobResult(
                chunk_id=chunk.id,
                extract=extract,
                automatic_retry_count=attempt,
                response_schema_validation_passed=True,
                citation_validation_passed=True,
                structural_diagnostic=diagnostic,
            )
        except json.JSONDecodeError as exc:
            diagnostic = StructuralDiagnostic(
                failure_stage="json_parse",
                json_mode_requested=json_mode,
                error=_json_error_summary(exc),
            )
            if attempt < max_attempts - 1:
                messages = _retry_messages(messages, "The previous response was not valid JSON.")
                continue
            return ExtractionJobResult(
                chunk_id=chunk.id,
                extract=None,
                error="malformed JSON",
                automatic_retry_count=attempt,
                failure_category="json_parse",
                structural_diagnostic=diagnostic,
            )
        except ValidationError as exc:
            schema_issues = _schema_validation_issues(exc)
            diagnostic = structural_diagnostic(
                raw_data=raw_data,
                normalized_data=data,
                failure_stage="schema",
                finish_reason=completion.finish_reason if completion is not None else None,
                json_mode_requested=json_mode,
                schema_issues=schema_issues,
                error="response schema validation failed",
            )
            if attempt < max_attempts - 1:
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
                structural_diagnostic=diagnostic,
            )
        except SectionExtractValidationError as exc:
            diagnostic = structural_diagnostic(
                raw_data=raw_data,
                normalized_data=data,
                failure_stage="citation",
                finish_reason=completion.finish_reason if completion is not None else None,
                json_mode_requested=json_mode,
                error="citation validation failed",
            )
            if attempt < max_attempts - 1:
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
                structural_diagnostic=diagnostic,
            )
        except BadRequestError:
            if json_mode:
                return extract_section(
                    client,
                    model,
                    chunk,
                    pages,
                    json_mode=False,
                    max_attempts=max_attempts,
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


def parse_provider_json_object(payload: str) -> dict[str, Any]:
    text = _strip_markdown_json_fence(payload)
    decoder = json.JSONDecoder()
    start = text.find("{")
    if start == -1:
        raise json.JSONDecodeError("no JSON object found", text, 0)
    data, end = decoder.raw_decode(text[start:])
    trailing = text[start + end :].strip()
    if trailing:
        raise json.JSONDecodeError("extra content after JSON object", text, start + end)
    if not isinstance(data, dict):
        raise json.JSONDecodeError("top-level JSON value is not an object", text, start)
    return data


def adapt_provider_section_payload(payload: dict[str, Any]) -> dict[str, Any]:
    normalized = _normalize_key_aliases(payload)
    for field_name in SECTION_LIST_FIELDS:
        normalized.setdefault(field_name, [])
    normalized.setdefault("document_profile", None)
    _separate_resource_like_actors(normalized)
    return normalized


def structural_diagnostic(
    *,
    raw_data: dict[str, Any] | None,
    normalized_data: dict[str, Any] | None,
    failure_stage: Literal[
        "transport",
        "json_parse",
        "schema",
        "citation",
        "internal_application_error",
        "none",
    ],
    finish_reason: str | None,
    json_mode_requested: bool,
    schema_issues: tuple[SchemaValidationIssue, ...] = (),
    error: str | None = None,
) -> StructuralDiagnostic:
    return StructuralDiagnostic(
        failure_stage=failure_stage,
        top_level_keys=tuple(sorted(raw_data.keys())) if isinstance(raw_data, dict) else (),
        normalized_top_level_keys=tuple(sorted(normalized_data.keys())) if isinstance(normalized_data, dict) else (),
        fields=tuple(_structure_entries(raw_data)) if isinstance(raw_data, dict) else (),
        normalized_fields=tuple(_structure_entries(normalized_data)) if isinstance(normalized_data, dict) else (),
        schema_issues=schema_issues,
        finish_reason=finish_reason,
        json_mode_requested=json_mode_requested,
        error=error,
    )


def _strip_markdown_json_fence(payload: str) -> str:
    text = payload.strip()
    match = re.fullmatch(r"```(?:json|JSON)?\s*(.*?)\s*```", text, flags=re.DOTALL)
    if match:
        return match.group(1).strip()
    return text


def _normalize_key_aliases(value: Any) -> Any:
    if isinstance(value, list):
        return [_normalize_key_aliases(item) for item in value]
    if not isinstance(value, dict):
        return value
    normalized: dict[str, Any] = {}
    for key, item in value.items():
        normalized_key = KEY_ALIASES.get(key, key)
        normalized[normalized_key] = _normalize_key_aliases(item)
    return normalized


def _separate_resource_like_actors(payload: dict[str, Any]) -> None:
    actors = payload.get("actors")
    resources = payload.get("resources")
    if not isinstance(actors, list):
        return
    if resources is None:
        resources = []
        payload["resources"] = resources
    if not isinstance(resources, list):
        return

    kept_actors: list[Any] = []
    for actor in actors:
        if isinstance(actor, dict) and _is_resource_like_actor_object(actor):
            resources.append(_resource_from_actor_object(actor))
        else:
            kept_actors.append(actor)
    payload["actors"] = kept_actors


def _is_resource_like_actor_object(actor: dict[str, Any]) -> bool:
    actor_type = _normalized_token(actor.get("actor_type"))
    name = _normalized_token(actor.get("name"))
    resource_terms = {
        "resource",
        "entity",
        "asset",
        "assets",
        "stablecoin",
        "stablecoins",
        "token",
        "tokens",
        "reserve",
        "reserves",
        "cash",
        "collateral",
        "redemption",
    }
    return actor_type in resource_terms or name in resource_terms


def _resource_from_actor_object(actor: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": actor.get("name"),
        "entity_type": actor.get("actor_type") or actor.get("entity_type"),
        "description": actor.get("role") or actor.get("description"),
        "page": actor.get("page"),
        "quote": actor.get("quote"),
    }


def _normalized_token(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    normalized = re.sub(r"[^a-z0-9]+", " ", value.casefold())
    return normalized.strip()


def _structure_entries(value: Any, path: str = "<root>", depth: int = 0) -> list[JsonStructureEntry]:
    if depth > 3:
        return []
    json_type = _json_type(value)
    keys = tuple(sorted(value.keys())) if isinstance(value, dict) else ()
    entries = [JsonStructureEntry(path=path, json_type=json_type, keys=keys)]
    if isinstance(value, dict):
        for key, item in sorted(value.items()):
            entries.extend(_structure_entries(item, f"{path}.{key}" if path != "<root>" else key, depth + 1))
    elif isinstance(value, list) and value:
        first = value[0]
        entries.extend(_structure_entries(first, f"{path}[]", depth + 1))
    return entries


def _json_type(value: Any) -> str:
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


def _json_error_summary(exc: json.JSONDecodeError) -> str:
    return f"{exc.msg} at position {exc.pos}"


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
    response = _create_chat_completion_with_transport_retries(client, kwargs)
    choice = response.choices[0]
    return ChatCompletionPayload(
        content=choice.message.content or "",
        finish_reason=getattr(choice, "finish_reason", None),
    )


def _create_chat_completion_with_transport_retries(client: OpenAI, kwargs: dict) -> object:
    for attempt in range(TRANSPORT_RETRY_COUNT + 1):
        try:
            return client.chat.completions.create(**kwargs)
        except (APIConnectionError, APITimeoutError, httpx.TransportError):
            if attempt >= TRANSPORT_RETRY_COUNT:
                raise
            delay = TRANSPORT_RETRY_BASE_SECONDS * (2**attempt) + random.uniform(0, 0.2)
            time.sleep(delay)
    raise RuntimeError("unreachable transport retry state")
