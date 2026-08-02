from __future__ import annotations

import os
import sys
import argparse
from pathlib import Path
from types import SimpleNamespace

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sagebrief.config import Settings
from sagebrief.chunking import build_page_chunks
from sagebrief.integrations.doubleword import doubleword_client_from_env, extract_section
from sagebrief.pipeline import extract_path_to_pipeline


SHORT_PDF = ROOT / "demo_docs" / "WPRC SG -2026-JUL-14- - Stablecoins (1).pdf"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run sanitized live Doubleword diagnostics.")
    parser.add_argument("--chunk-id", choices=["chunk_001", "chunk_002"], help="Submit only one chunk.")
    parser.add_argument("--pages", help="Submit exactly these comma-separated PDF pages as one diagnostic chunk.")
    args = parser.parse_args()
    if args.chunk_id and args.pages:
        parser.error("--chunk-id and --pages are mutually exclusive")

    load_dotenv(ROOT / ".env", override=False)
    settings = Settings.from_env()
    extracted = extract_path_to_pipeline(SHORT_PDF)
    chunks_by_id = {chunk.id: chunk for chunk in extracted.chunks}
    client = doubleword_client_from_env(settings)
    counted_client, call_counter = _counted_client(client)

    if args.pages:
        page_numbers = [int(value.strip()) for value in args.pages.split(",") if value.strip()]
        selected_pages = [page for page in extracted.document.pages if page.page in set(page_numbers)]
        if [page.page for page in selected_pages] != page_numbers:
            raise ValueError("requested page list is not available in the short PDF")
        chunks = build_page_chunks(selected_pages)
        if len(chunks) != 1:
            raise ValueError("requested pages did not form exactly one diagnostic chunk")
        chunk_sequence = chunks
    else:
        chunk_ids = (args.chunk_id,) if args.chunk_id else ("chunk_002", "chunk_001")
        chunk_sequence = [chunks_by_id[chunk_id] for chunk_id in chunk_ids]
    passed_chunks = 0
    for chunk in chunk_sequence:
        chunk_id = chunk.id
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
        print(f"{chunk_id}: resolved citation count {_resolved_citation_count(result.extract)}")
        if result.passed:
            passed_chunks += 1
            print(f"{chunk_id}: citations resolved from supplied evidence IDs yes")
        _print_diagnostic(chunk_id, result)
        if not result.passed:
            print(f"live calls: {call_counter['count']}")
            print("short document passed chunks: no")
            return 1

    print(f"live calls: {call_counter['count']}")
    print(f"submitted chunks passed: {passed_chunks}/{len(chunk_sequence)}")
    print("short document passed chunks: yes" if not (args.chunk_id or args.pages) else "target chunk passed: yes")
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
    if diagnostic.truncated:
        print(f"{chunk_id}: truncated yes")
    if diagnostic.token_usage is not None:
        usage = diagnostic.token_usage
        print(
            f"{chunk_id}: usage prompt={usage.prompt_tokens} completion={usage.completion_tokens} "
            f"total={usage.total_tokens}"
        )
    if diagnostic.evidence_registry_size_by_page:
        print(
            f"{chunk_id}: evidence registry "
            + ", ".join(f"p{item.page}:{item.count}" for item in diagnostic.evidence_registry_size_by_page)
        )
    if diagnostic.provider_item_counts:
        print(
            f"{chunk_id}: provider item counts "
            + ", ".join(f"{item.field}:{item.count}" for item in diagnostic.provider_item_counts)
        )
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


def _resolved_citation_count(extract) -> int:
    if extract is None:
        return 0
    total = 1 if extract.document_profile is not None else 0
    for field_name in (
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
    ):
        total += len(getattr(extract, field_name))
    return total


if __name__ == "__main__":
    raise SystemExit(main())
