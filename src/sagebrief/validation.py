from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Iterable

from jsonschema import Draft202012Validator, FormatChecker
from pydantic import ValidationError

from .models import Briefing, DocumentClassification, PageText, template_for_domain


class BriefingValidationError(ValueError):
    """Raised when a briefing candidate fails schema or grounding checks."""


def load_json(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def schema_path() -> Path:
    return Path(__file__).resolve().parents[2] / "schema" / "briefing.schema.json"


def load_briefing_schema(path: str | Path | None = None) -> dict:
    return load_json(path or schema_path())


def validate_json_schema(payload: dict, *, schema: dict | None = None) -> None:
    validator = Draft202012Validator(schema or load_briefing_schema(), format_checker=FormatChecker())
    errors = sorted(validator.iter_errors(payload), key=lambda error: list(error.path))
    if errors:
        details = "; ".join(_format_json_schema_error(error) for error in errors[:5])
        raise BriefingValidationError(f"JSON schema validation failed: {details}")


def validate_briefing_payload(
    payload: dict,
    *,
    pages: Iterable[PageText] | dict[int, str],
    filename: str,
    page_count: int,
    classification: DocumentClassification | None = None,
) -> Briefing:
    candidate = copy.deepcopy(payload)
    _mark_application_validated(candidate)
    validate_json_schema(candidate)

    pages_by_number = _pages_by_number(pages)
    expected_template_id = (
        classification.template_id if classification is not None else template_for_domain(candidate["document"]["domain"])
    )

    try:
        return Briefing.model_validate(
            candidate,
            context={
                "application_validated": True,
                "pages_by_number": pages_by_number,
                "expected_filename": filename,
                "expected_page_count": page_count,
                "expected_template_id": expected_template_id,
            },
        )
    except ValidationError as exc:
        raise BriefingValidationError(str(exc)) from exc


def _mark_application_validated(candidate: dict) -> None:
    validation = candidate.setdefault("validation", {})
    validation["schema_valid"] = True
    validation["citation_ids_valid"] = True
    validation["quotes_verified"] = True


def _pages_by_number(pages: Iterable[PageText] | dict[int, str]) -> dict[int, str]:
    if isinstance(pages, dict):
        return dict(pages)
    return {page.page: page.text for page in pages}


def _format_json_schema_error(error) -> str:
    path = ".".join(str(part) for part in error.absolute_path) or "<root>"
    validator = error.validator
    expected = error.validator_value
    if validator == "maxItems":
        return f"{path}: expected at most {expected} items"
    if validator == "minItems":
        return f"{path}: expected at least {expected} items"
    if validator == "maxLength":
        return f"{path}: expected string length at most {expected}"
    if validator == "minLength":
        return f"{path}: expected string length at least {expected}"
    if validator == "type":
        return f"{path}: expected JSON type {expected}"
    if validator == "required":
        missing = ", ".join(str(item) for item in expected)
        return f"{path}: missing required field(s): {missing}"
    if validator == "additionalProperties":
        extra = sorted(set(error.instance) - set(error.schema.get("properties", {}))) if isinstance(error.instance, dict) else []
        if extra:
            return f"{path}: unexpected field(s): {', '.join(str(item) for item in extra)}"
        return f"{path}: unexpected additional field"
    if validator == "enum":
        return f"{path}: expected one of the declared enum values"
    if validator == "const":
        return f"{path}: expected declared constant value"
    if validator == "pattern":
        return f"{path}: expected value matching declared pattern"
    if validator in {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"}:
        return f"{path}: failed numeric constraint {validator}={expected}"
    return f"{path}: failed schema constraint {validator}"
