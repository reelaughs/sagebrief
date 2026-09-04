"""One explicitly invoked Stage 3 call; prints only sanitized diagnostics."""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sagebrief.config import Settings
from sagebrief.integrations.doubleword import citation_validation_status, response_schema_status
from sagebrief.integrations.kimi_stage3 import map_sections_through_kimi
from sagebrief.pipeline import extract_path_to_pipeline
from sagebrief.schema_diagnostics import SCHEMA_DIAGNOSTIC_PATH


def main() -> int:
    load_dotenv(ROOT / ".env", override=False)
    settings = Settings.from_env()
    if (settings.aiand_model != "moonshotai/kimi-k2.7-code"
            or settings.request_timeout_seconds != 90 or settings.stage3_provider != "aiand"):
        print("Stopped before provider call: unexpected model, deadline or provider configuration.")
        return 2
    extraction = extract_path_to_pipeline(ROOT / "demo_docs" / "WPRC SG -2026-JUL-14- - Stablecoins (1).pdf")
    chunk = next(item for item in extraction.chunks if item.id == "chunk_001")
    print(json.dumps({"status": "starting", "model": settings.aiand_model,
                      "chunk_id": chunk.id, "pages": chunk.pages, "deadline_seconds": 90}), flush=True)
    started = perf_counter()
    result = map_sections_through_kimi(
        [chunk], extraction.document.pages, settings, document_hash=extraction.document_hash,
        json_mode=True, max_attempts=1, allow_abstention_retry=False, stop_on_first_failure=True,
    )[0]
    elapsed = round(perf_counter() - started, 3)
    diagnostic = result.structural_diagnostic
    record = result.attempt_records[-1] if result.attempt_records else None
    saved = None
    if record is not None and SCHEMA_DIAGNOSTIC_PATH.exists():
        for line in SCHEMA_DIAGNOSTIC_PATH.read_text(encoding="utf-8").splitlines():
            candidate = json.loads(line)
            if candidate["attempt_id"] == record.attempt_id:
                saved = candidate
    report = {
        "model": settings.aiand_model, "elapsed_seconds": elapsed,
        "terminal_status": record.terminal_status if record else "internal_application_error",
        "finish_reason": diagnostic.finish_reason if diagnostic else None,
        "failure_category": result.failure_category,
        "schema_validation": response_schema_status(result),
        "citation_validation": citation_validation_status(result),
        "citation_errors": [asdict(failure) for failure in result.citation_failures],
        "chunk_id": chunk.id, "pages": chunk.pages,
        "sections_passed": int(result.passed), "required_sections": len(extraction.chunks),
        "kimi_calls": len(result.attempt_records), "automatic_retries": result.retry_count,
        "schema_diagnostic": saved,
        "evidence_resolution": saved["evidence_resolution"] if saved else
            {"status": "resolved" if result.response_schema_validation_passed else "not_assessed"},
    }
    target = ROOT / "logs" / "kimi_schema_controlled_report.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0 if result.passed else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(json.dumps({"status": "diagnostic_runner_failed", "exception_class": type(exc).__name__}))
        raise SystemExit(2)
