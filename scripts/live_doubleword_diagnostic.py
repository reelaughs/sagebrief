from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sagebrief.config import Settings
from sagebrief.integrations.doubleword import doubleword_client_from_env, extract_section
from sagebrief.pipeline import extract_path_to_pipeline


SHORT_PDF = ROOT / "demo_docs" / "WPRC SG -2026-JUL-14- - Stablecoins (1).pdf"


def main() -> int:
    load_dotenv(ROOT / ".env", override=False)
    settings = Settings.from_env()
    extracted = extract_path_to_pipeline(SHORT_PDF)
    chunks_by_id = {chunk.id: chunk for chunk in extracted.chunks}
    client = doubleword_client_from_env(settings)
    counted_client, call_counter = _counted_client(client)

    for chunk_id in ("chunk_002", "chunk_001"):
        chunk = chunks_by_id[chunk_id]
        result = extract_section(
            counted_client,
            settings.doubleword_model or "",
            chunk,
            extracted.document.pages,
            json_mode=True,
            max_attempts=1,
        )
        print(f"{chunk_id}: {'passed' if result.passed else 'failed'}")
        print(f"{chunk_id}: pages {chunk.pages[0]}-{chunk.pages[-1]}")
        print(f"{chunk_id}: failure stage {result.failure_category or 'none'}")
        print(f"{chunk_id}: response schema {'passed' if result.response_schema_validation_passed else 'failed'}")
        print(f"{chunk_id}: citation validation {'passed' if result.citation_validation_passed else 'failed'}")
        print(f"{chunk_id}: automatic retries {result.automatic_retry_count}")
        if result.passed:
            print(f"{chunk_id}: citations resolved from supplied evidence IDs yes")
        _print_diagnostic(chunk_id, result)
        if not result.passed:
            print(f"live calls: {call_counter['count']}")
            print("short document passed chunks: no")
            return 1

    print(f"live calls: {call_counter['count']}")
    print("short document passed chunks: yes")
    return 0


def _counted_client(client):
    counter = {"count": 0}
    original_create = client.chat.completions.create

    def counted_create(**kwargs):
        counter["count"] += 1
        return original_create(**kwargs)

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=counted_create))), counter


def _print_diagnostic(chunk_id: str, result) -> None:
    diagnostic = result.structural_diagnostic
    if diagnostic is None:
        return
    print(f"{chunk_id}: diagnostic stage {diagnostic.failure_stage}")
    print(f"{chunk_id}: JSON mode requested {'yes' if diagnostic.json_mode_requested else 'no'}")
    if diagnostic.finish_reason:
        print(f"{chunk_id}: finish reason {diagnostic.finish_reason}")
    if diagnostic.top_level_keys:
        print(f"{chunk_id}: top-level keys {', '.join(diagnostic.top_level_keys)}")
    if diagnostic.normalized_top_level_keys:
        print(f"{chunk_id}: normalized top-level keys {', '.join(diagnostic.normalized_top_level_keys)}")
    for entry in diagnostic.normalized_fields[:16]:
        key_suffix = f"; keys={','.join(entry.keys)}" if entry.keys else ""
        print(f"{chunk_id}: field {entry.path} type={entry.json_type}{key_suffix}")
    issues = result.schema_validation_issues or diagnostic.schema_issues
    for issue in issues[:12]:
        print(
            f"{chunk_id}: schema issue {issue.path}; {issue.issue}; "
            f"expected {issue.expected_type}; received {issue.received_type}"
        )
    failures = result.citation_failures or diagnostic.citation_failures
    for failure in failures[:20]:
        print(
            f"{chunk_id}: citation {failure.citation_id}; page {failure.cited_page}; "
            f"quote_length {failure.quotation_length}; reason {failure.reason_code}; "
            f"exact {failure.exact_match_passed}; "
            f"unicode_whitespace {failure.unicode_whitespace_match_passed}; "
            f"line_wrap_hyphenation {failure.line_wrap_hyphenation_match_passed}; "
            f"typographic_punctuation {failure.typographic_punctuation_match_passed}"
        )


if __name__ == "__main__":
    raise SystemExit(main())
