"""Content-free, persistent diagnostics for the Stage 3 schema boundary."""
from __future__ import annotations

import json
import re
import warnings
from pathlib import Path
from typing import Any

from pydantic import ValidationError


SCHEMA_DIAGNOSTIC_PATH = Path("logs") / "stage3_schema_diagnostics.jsonl"


def _key(value: object) -> str:
    text = str(value)
    return text if re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]{0,79}", text) else "<redacted-key>"


def _path(location: tuple) -> str:
    return "$" + "".join(f"[{part}]" if isinstance(part, int) else f".{_key(part)}" for part in location)


def _shape(value: Any) -> dict:
    if value is None:
        return {"type": "null"}
    if isinstance(value, bool):
        return {"type": "boolean"}
    if isinstance(value, str):
        return {"type": "string", "length": len(value)}
    if isinstance(value, list):
        return {"type": "array", "length": len(value), "item_types": sorted({_shape(item)["type"] for item in value})}
    if isinstance(value, dict):
        return {"type": "object", "field_count": len(value)}
    return {"type": "integer" if isinstance(value, int) else "number"}


def _field_schema(schema: dict, location: tuple) -> dict:
    node = schema
    for part in (*location, None):
        while "$ref" in node:
            node = schema.get("$defs", {}).get(node["$ref"].rsplit("/", 1)[-1], {})
        if "anyOf" in node:
            node = next((item for item in node["anyOf"] if item.get("type") != "null"), {})
            while "$ref" in node:
                node = schema.get("$defs", {}).get(node["$ref"].rsplit("/", 1)[-1], {})
        if part is None:
            return node
        node = node.get("items", {}) if isinstance(part, int) else node.get("properties", {}).get(part, {})
    return {}


def evidence_resolution_summary(payload: dict, registry: list, pages: list[int]) -> dict:
    lookup = {passage.evidence_id: passage for passage in registry}
    references = []

    def visit(value: Any, location: tuple = ()) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                child_path = (*location, key)
                if key in {"evidence_ids", "evidenceIds"}:
                    if not isinstance(child, list):
                        references.append({"path": _path(child_path), "status": "invalid_reference_type"})
                    elif not child:
                        references.append({"path": _path(child_path), "status": "empty_references"})
                    else:
                        for index, identifier in enumerate(child):
                            passage = lookup.get(identifier) if isinstance(identifier, str) else None
                            status = "resolved" if passage is not None else "unknown_id"
                            if not isinstance(identifier, str):
                                status = "invalid_reference_type"
                            elif passage is not None and passage.page not in pages:
                                status = "out_of_chunk"
                            references.append({"path": _path((*child_path, index)), "status": status})
                else:
                    visit(child, child_path)
        elif isinstance(value, list):
            for index, child in enumerate(value):
                visit(child, (*location, index))

    visit(payload)
    return {
        "status": ("not_present" if not references else "resolved" if all(item["status"] == "resolved" for item in references) else "failed"),
        "reference_count": len(references),
        "resolved_count": sum(item["status"] == "resolved" for item in references),
        "unknown_id_count": sum(item["status"] == "unknown_id" for item in references),
        "out_of_chunk_count": sum(item["status"] == "out_of_chunk" for item in references),
        "failures": [item for item in references if item["status"] != "resolved"],
    }


def persist_schema_diagnostic(*, attempt: Any, finish_reason: str | None, raw_data: dict,
                              normalized_keys: list[str], schema: dict, registry: list,
                              error: ValidationError | None = None) -> dict:
    issues = []
    for item in error.errors(include_url=False, include_context=False) if error is not None else ():
        location = item.get("loc", ())
        field = _field_schema(schema, location)
        expected = {key: field[key] for key in (
            "type", "enum", "const", "minLength", "maxLength", "minItems", "maxItems",
            "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "pattern",
        ) if key in field}
        code = item["type"]
        if code == "missing":
            expected["required"] = True
        if code == "extra_forbidden":
            expected["allowed"] = False
        received = {"type": "missing"} if code == "missing" else _shape(item.get("input"))
        issues.append({"path": _path(location), "error_type": code, "expected": expected,
                       "received": received,
                       "array_cardinality_violation": received["type"] == "array" and code in {"too_long", "too_short"}})
    evidence = evidence_resolution_summary(raw_data, registry, list(attempt.pages))
    for failure in evidence["failures"]:
        issues.append({"path": failure["path"], "error_type": failure["status"],
                       "expected": {"constraint": "nonempty references to supplied active-chunk evidence IDs"},
                       "received": {"type": "evidence_reference"}, "array_cardinality_violation": False})
    record = {
        "provider": attempt.provider_name, "model": attempt.model, "attempt_id": attempt.attempt_id,
        "chunk_id": attempt.chunk_id, "pages": list(attempt.pages),
        "finish_reason": finish_reason if finish_reason in {"stop", "length", "content_filter", "tool_calls", "function_call", None} else "other",
        "top_level_keys": sorted(_key(key) for key in raw_data),
        "normalized_top_level_keys": sorted(_key(key) for key in normalized_keys),
        "schema_errors": issues, "evidence_resolution": evidence,
        "missing_required_fields": any(item["error_type"] == "missing" for item in issues),
        "unknown_fields_present": any(item["error_type"] == "extra_forbidden" for item in issues),
        "array_cardinality_violation": any(item["array_cardinality_violation"] for item in issues),
    }
    try:
        SCHEMA_DIAGNOSTIC_PATH.parent.mkdir(parents=True, exist_ok=True)
        with SCHEMA_DIAGNOSTIC_PATH.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    except OSError:
        warnings.warn("Stage 3 schema diagnostic could not be persisted", RuntimeWarning, stacklevel=2)
    return record
