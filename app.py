from __future__ import annotations

import subprocess
import sys
import hashlib
import inspect
import os
import uuid
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

load_dotenv(ROOT / ".env", override=False)

from sagebrief.config import Settings
import sagebrief.integrations.aiand as aiand_module
from sagebrief.integrations.doubleword import (
    SECTION_EXTRACT_PROMPT_VERSION,
    sanitize_provider_error,
)
from sagebrief.merge import analysis_counts
from sagebrief.pdf import MAX_PDF_BYTES, PDFValidationError
from sagebrief.pipeline import (
    analysis_display_state,
    analysis_cache_key,
    extract_upload_to_pipeline,
    load_validated_fixture,
    run_core_analysis,
    run_doubleword_analysis,
    store_analysis_state,
    store_briefing_state,
    store_extraction_state,
)
from sagebrief.synthesis import (
    SYNTHESIS_CONTRACT_VERSION,
    sanitize_synthesis_error,
    synthesize_briefing_with_kimi,
    synthesis_cache_key,
)
import sagebrief.synthesis as synthesis_module
from sagebrief.ui.render import render_briefing
from sagebrief.validation import BriefingValidationError, schema_path


FIXTURE_PATH = ROOT / "tests" / "fixtures" / "valid_briefing.json"
MINIMAL_PDF_PATH = ROOT / "tests" / "fixtures" / "minimal.pdf"
ANALYSIS_STATE_VERSION = "stage3_transport_runtime_fix_v1"
SYNTHESIS_STATE_VERSION = "stage4_single_kimi_call_v1"
APP_SECTION_EXTRACTION_AUTOMATIC_RETRIES = 0


def main() -> None:
    st.set_page_config(page_title="SageBrief", page_icon=None, layout="wide")
    _render_page_style()
    _ensure_session_defaults()

    with st.sidebar:
        uploaded, show_fixture = _render_sidebar()

    extracted_document = st.session_state.get("extracted_document")
    document_chunks = st.session_state.get("document_chunks") or []

    if extracted_document is not None and document_chunks:
        _render_extraction_summary(extracted_document, document_chunks)
        _render_analysis_controls(extracted_document, document_chunks)
        briefing = st.session_state.get("briefing_result") or st.session_state.get("briefing")
        if briefing is not None:
            render_briefing(briefing, is_fixture=False)
    elif show_fixture:
        _render_fixture()
    else:
        _render_development_build_info()
        st.info("Upload a selectable-text PDF, then choose Validate and extract.")


def _render_page_style() -> None:
    st.markdown(
        """
        <style>
        :root {
          --sage-blue-25: #f6fbff;
          --sage-blue-50: #eaf7ff;
          --sage-blue-100: #d8efff;
          --sage-blue-200: #b9e1ff;
          --sage-blue-500: #4eb3ff;
          --sage-blue-700: #176caa;
          --sage-ink: #12344d;
        }
        html, body, [data-testid="stAppViewContainer"] {
          background: linear-gradient(180deg, var(--sage-blue-50) 0%, var(--sage-blue-25) 48%, #ffffff 100%);
          color: var(--sage-ink);
        }
        [data-testid="stSidebar"] {
          background: var(--sage-blue-100);
        }
        [data-testid="stHeader"] {
          background: rgba(234, 247, 255, 0.84);
        }
        div[data-testid="stVerticalBlockBorderWrapper"],
        div[data-testid="stExpander"],
        div[data-testid="stPopover"] {
          border-color: var(--sage-blue-200) !important;
        }
        button[kind="secondary"], button[kind="primary"] {
          border-color: var(--sage-blue-500) !important;
        }
        .sage-title {
          font-size: 2.7rem;
          line-height: 1.05;
          font-weight: 760;
          letter-spacing: 0;
          margin: 0 0 0.35rem 0;
          color: var(--sage-ink);
        }
        .sage-title .sage-word {
          color: var(--sage-blue-500);
        }
        .sage-subtitle {
          color: #265b7e;
          font-size: 1.05rem;
          max-width: 860px;
          margin-bottom: 1rem;
        }
        .sage-badge {
          display: inline-block;
          padding: 0.18rem 0.5rem;
          margin-right: 0.35rem;
          border: 1px solid var(--sage-blue-200);
          border-radius: 999px;
          background: #ffffff;
          color: var(--sage-blue-700);
          font-size: 0.78rem;
          font-weight: 650;
        }
        .sage-meta {
          color: #285a78;
          margin: 0.35rem 0 1rem 0;
        }
        .sage-item-spacer {
          height: 1.35rem;
        }
        .sage-section-spacer {
          height: 0.7rem;
        }
        .sage-muted {
          color: #5f7890;
        }
        </style>
        <h1 class="sage-title"><span class="sage-word">Sage</span>Brief</h1>
        <div class="sage-subtitle">Turn a paper into a meeting-ready briefing&mdash;with actors, mechanisms, risks, questions, and page-linked evidence.</div>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar():
    st.markdown("**Document check**")
    st.caption("PDF only. Maximum upload size: 20 MB.")
    uploaded = st.file_uploader(
        "PDF (max 20 MB)",
        type=["pdf"],
        help="SageBrief accepts one selectable-text PDF up to 20 MB.",
    )
    _clear_stale_upload_state(uploaded)
    generate = st.button("Validate and extract", disabled=uploaded is None)
    show_fixture = st.checkbox(
        "Show development fixture",
        value=False,
        help="Preview the approved deterministic fixture UI without treating it as an uploaded document.",
    )

    if generate and uploaded is not None:
        try:
            if getattr(uploaded, "size", 0) > MAX_PDF_BYTES:
                raise PDFValidationError("PDF exceeds the 20 MB size limit.")
            with st.spinner("Validating and extracting selectable text..."):
                result = extract_upload_to_pipeline(uploaded.getvalue(), filename=uploaded.name)
            store_extraction_state(st.session_state, result)
            _clear_synthesis_metadata()
            st.session_state["uploaded_file_key"] = _upload_key(uploaded)
            st.success("Extraction complete.")
        except PDFValidationError as exc:
            _clear_extraction_state()
            st.error(str(exc))

    return uploaded, show_fixture


def _render_extraction_summary(extracted_document, document_chunks: list) -> None:
    st.subheader("Extraction summary")
    st.markdown(f"**Filename:** {extracted_document.filename}")
    st.markdown("**Status:** Ready for analysis")
    columns = st.columns(3)
    columns[0].metric("Pages", extracted_document.page_count)
    columns[1].metric("Characters", f"{extracted_document.total_character_count:,}")
    columns[2].metric("Chunks", len(document_chunks))
    _render_development_build_info()


def _render_analysis_controls(extracted_document, document_chunks: list) -> None:
    settings = Settings.from_env()
    document_hash = st.session_state.get("document_hash") or ""
    current_cache_key = analysis_cache_key(
        document_hash,
        settings.stage3_model_id,
        SECTION_EXTRACT_PROMPT_VERSION,
    )
    cached = (
        st.session_state.get("analysis_cache_key") == current_cache_key
        and st.session_state.get("merged_analysis") is not None
    )

    if cached:
        _render_analysis_summary()
        _render_section_review()
        failed_chunks = _failed_chunk_ids()
        if failed_chunks:
            retry_label = _retry_failed_label(failed_chunks)
            if st.button(retry_label):
                _run_analysis(extracted_document, document_chunks, settings, retry_chunk_ids=set(failed_chunks))
        if _analysis_ready_for_synthesis():
            _render_synthesis_controls(extracted_document, settings)
        if st.button("Run analysis again"):
            st.session_state["confirm_replace_analysis"] = True
        if st.session_state.get("confirm_replace_analysis"):
            st.warning("Running analysis again will replace the existing successful intermediate analysis.")
            confirm = st.checkbox("Confirm replacing current analysis")
            if confirm and st.button("Confirm and run analysis again"):
                st.session_state["confirm_replace_analysis"] = False
                _run_analysis(extracted_document, document_chunks, settings)
        return

    st.info("Extraction complete. AI briefing generation is the next stage.")
    if st.button("Analyze document"):
        _run_analysis(extracted_document, document_chunks, settings)


def _run_analysis(extracted_document, document_chunks: list, settings: Settings, *, retry_chunk_ids=None) -> None:
    progress = st.empty()

    def update_progress(index: int, total: int, _chunk_id: str, state: str) -> None:
        if state == "starting":
            progress.info(f"Starting section {index} of {total}")
        elif state == "waiting":
            progress.info(f"Waiting for section {index} of {total}")
        elif state == "passed":
            progress.info(f"Section {index} of {total} passed")
        else:
            progress.warning(f"Section {index} of {total} failed")

    try:
        if retry_chunk_ids:
            labels = []
            for chunk_id in sorted(retry_chunk_ids):
                chunk = _chunk_by_id(chunk_id)
                labels.append(_page_range_label(chunk.pages if chunk else []))
            progress.info("Retrying failed section " + ", ".join(labels))
        result = run_core_analysis(
            document=extracted_document,
            chunks=document_chunks,
            document_hash=st.session_state.get("document_hash") or "",
            settings=settings,
            json_mode=True,
            max_attempts=APP_SECTION_EXTRACTION_AUTOMATIC_RETRIES + 1,
            stop_on_first_failure=True,
            allow_abstention_retry=True,
            existing_results=st.session_state.get("section_map_results") or [],
            retry_chunk_ids=retry_chunk_ids,
            progress_callback=update_progress,
        )
        store_analysis_state(st.session_state, result)
        _clear_synthesis_metadata()
        st.session_state["analysis_state_version"] = ANALYSIS_STATE_VERSION
        progress.empty()
        _render_analysis_summary()
        _render_section_review()
        if _analysis_ready_for_synthesis():
            _render_synthesis_controls(extracted_document, settings)
    except Exception as exc:
        progress.empty()
        st.session_state["analysis_error"] = sanitize_provider_error(exc)
        st.error(sanitize_provider_error(exc))


def _render_synthesis_controls(extracted_document, settings: Settings) -> None:
    merged = st.session_state.get("merged_analysis")
    document_hash = st.session_state.get("document_hash") or ""
    if merged is None:
        return
    current_cache_key = synthesis_cache_key(
        document_hash=document_hash,
        merged=merged,
        model_id=settings.aiand_model,
    )
    if st.session_state.get("briefing") is not None and st.session_state.get("synthesis_cache_key") == current_cache_key:
        st.success("Briefing generated from validated section analysis.")
        return
    running = bool(st.session_state.get("synthesis_running"))
    if st.button("Generate briefing", disabled=running):
        _run_synthesis(extracted_document, merged, document_hash, settings)


def _run_synthesis(extracted_document, merged, document_hash: str, settings: Settings) -> None:
    st.session_state["synthesis_running"] = True
    _start_synthesis_attempt(document_hash)
    st.info(
        "Synthesizing source-grounded briefing with Kimi... "
        "This reasoning model may take a few minutes."
    )
    try:
        with st.spinner("Synthesizing source-grounded briefing with Kimi..."):
            result = synthesize_briefing_with_kimi(
                document=extracted_document,
                merged=merged,
                document_hash=document_hash,
                settings=settings,
                schema_path=schema_path(),
            )
        _store_synthesis_metadata(result)
        _assert_valid_synthesis_accounting()
        store_briefing_state(st.session_state, result.briefing, cache_key=result.cache_key)
        st.success("Briefing generated.")
    except Exception as exc:
        _store_synthesis_error_metadata(exc)
        st.session_state["briefing"] = None
        st.session_state["synthesis_status"] = "failed"
        st.session_state["synthesis_error"] = sanitize_synthesis_error(exc)
        st.error("Synthesis failed: " + st.session_state["synthesis_error"])
    finally:
        st.session_state["synthesis_running"] = False


def _render_analysis_summary() -> None:
    analysis_result = st.session_state.get("analysis_result")
    merged = analysis_result.merged if analysis_result is not None else st.session_state.get("merged_analysis")
    map_results = analysis_result.map_results if analysis_result is not None else st.session_state.get("section_map_results") or []
    if merged is None:
        return
    counts = analysis_counts(merged)
    passed_count = sum(1 for item in map_results if item.passed)
    required_count = int(st.session_state.get("required_chunk_count") or len(map_results))
    analysis_status = st.session_state.get("analysis_status")
    is_partial = analysis_status in {"partial_failure", "suspicious_empty_extraction"}
    display_state = analysis_display_state(
        passed_count=passed_count,
        required_count=required_count,
        partial_failure=is_partial,
        analysis_status=analysis_status,
    )
    st.subheader("Intermediate analysis summary")
    st.caption("Intermediate extraction - final narrative not yet synthesized.")
    if is_partial:
        st.warning(display_state["message"])
        st.markdown(f"**Status:** {display_state['status']}")
        st.warning(display_state["readiness"])
    st.markdown(f"**Detected document type:** {counts['document_type']}")
    st.markdown(f"**Detected purpose:** {counts['purpose']}")
    columns = st.columns(5)
    columns[0].metric("Processed chunks", f"{passed_count}/{required_count}")
    columns[1].metric("Actors", counts["actor_count"])
    columns[2].metric("Claims", counts["claim_count"])
    columns[3].metric("Mechanisms", counts["mechanism_count"])
    columns[4].metric("Assumptions", counts["assumption_count"])
    columns = st.columns(3)
    columns[0].metric("Risks", counts["risk_count"])
    columns[1].metric("Terms", counts["term_count"])
    columns[2].metric("Resources", counts["resource_count"])
    columns = st.columns(2)
    columns[0].metric("Unique citations", counts["unique_citation_count"])
    columns[1].metric("Citation references", counts["citation_reference_count"])
    if not is_partial:
        st.markdown(f"**Status:** {display_state['status']}")


def _response_schema_status(result) -> str:
    if bool(_result_attr(result, "response_schema_validation_passed", False)):
        return "passed"
    category = _result_attr(result, "failure_category", None)
    if category in {
        "internal_application_error",
        "transport",
        "provider_deadline_exceeded",
        "truncated_completion",
        "json_parse",
    }:
        return "not run"
    return "failed"


def _citation_validation_status(result) -> str:
    if bool(_result_attr(result, "citation_validation_passed", False)):
        return "passed"
    category = _result_attr(result, "failure_category", None)
    if category in {
        "internal_application_error",
        "transport",
        "provider_deadline_exceeded",
        "truncated_completion",
        "json_parse",
        "response_schema",
    }:
        return "not run"
    return "failed"


def _render_section_review() -> None:
    map_results = st.session_state.get("section_map_results") or []
    with st.expander("Section extraction review"):
        st.caption("Intermediate extraction - final narrative not yet synthesized.")
        for result in map_results:
            chunk_id = _result_attr(result, "chunk_id", "unknown_chunk")
            chunk = _chunk_by_id(chunk_id)
            page_range = _page_range_label(chunk.pages if chunk else [])
            status = "pass" if _result_passed(result) else "fail"
            st.markdown(f"**{chunk_id}** | {page_range} | {status}")
            st.caption(
                f"response schema: {_response_schema_status(result)} | "
                f"citation validation: {_citation_validation_status(result)} | "
                f"initial calls: {_result_attr(result, 'initial_call_count', 1)} | "
                f"corrective abstention retries: {_result_attr(result, 'corrective_abstention_retry_count', 0)} | "
                f"other automatic retries: {_result_attr(result, 'automatic_retry_count', 0)} | "
                f"explicit user retries: {_result_attr(result, 'user_retry_count', 0)}"
            )
            failure_category = _result_attr(result, "failure_category", None)
            if failure_category:
                st.caption("failure category: " + failure_category.replace("_", " "))
            if _result_attr(result, "schema_validation_issues", ()) or _result_attr(result, "structural_diagnostic", None) is not None:
                with st.expander(f"Development diagnostics for {chunk_id}"):
                    _render_structural_diagnostic(result)
            extract = _result_attr(result, "extract", None)
            if extract is not None:
                counts = _section_counts(extract)
                st.write(
                    " | ".join(
                        f"{name}: {count}" for name, count in counts.items() if count
                    )
                    or "No extracted items."
                )
                preview = _section_preview(extract)
                if preview:
                    st.caption(preview)
            error = _result_attr(result, "error", None)
            if error:
                st.caption("error: " + error)


def _render_structural_diagnostic(result) -> None:
    diagnostic = _result_attr(result, "structural_diagnostic", None)
    if diagnostic is not None:
        st.caption(f"failure stage: {diagnostic.failure_stage}")
        st.caption(f"JSON mode requested: {'yes' if diagnostic.json_mode_requested else 'no'}")
        if diagnostic.finish_reason:
            st.caption(f"finish reason: {diagnostic.finish_reason}")
        if getattr(diagnostic, "truncated", False):
            st.caption("truncated: yes")
        token_usage = getattr(diagnostic, "token_usage", None)
        if token_usage is not None:
            usage_parts = []
            if token_usage.prompt_tokens is not None:
                usage_parts.append(f"prompt tokens: {token_usage.prompt_tokens}")
            if token_usage.completion_tokens is not None:
                usage_parts.append(f"completion tokens: {token_usage.completion_tokens}")
            if token_usage.total_tokens is not None:
                usage_parts.append(f"total tokens: {token_usage.total_tokens}")
            if usage_parts:
                st.caption("usage: " + " | ".join(usage_parts))
        evidence_counts = getattr(diagnostic, "evidence_registry_size_by_page", ()) or ()
        if evidence_counts:
            st.caption(
                "evidence registry: "
                + ", ".join(f"p. {item.page}: {item.count}" for item in evidence_counts)
            )
        provider_counts = getattr(diagnostic, "provider_item_counts", ()) or ()
        if provider_counts:
            st.caption(
                "provider item counts: "
                + ", ".join(f"{item.field}: {item.count}" for item in provider_counts)
            )
        attempts = _result_attr(result, "attempt_records", ()) or ()
        if attempts:
            st.markdown("Provider attempt records")
            for attempt in attempts:
                elapsed = getattr(attempt, "elapsed_seconds", None)
                elapsed_text = f"{elapsed:.3f}s" if isinstance(elapsed, (int, float)) else "not completed"
                deadline = getattr(attempt, "configured_deadline_seconds", None)
                st.caption(
                    f"{getattr(attempt, 'attempt_id', 'unknown')}: "
                    f"{getattr(attempt, 'call_type', 'unknown')} | "
                    f"{getattr(attempt, 'terminal_status', 'unknown')} | "
                    f"deadline {deadline if deadline is not None else 'not set'}s | "
                    f"elapsed {elapsed_text}"
                )
                error_code = getattr(attempt, "sanitized_error_code", None)
                if error_code:
                    st.caption(f"error code: {error_code}")
        if diagnostic.top_level_keys:
            st.caption("top-level keys: " + ", ".join(diagnostic.top_level_keys))
        if diagnostic.normalized_top_level_keys:
            st.caption("normalized top-level keys: " + ", ".join(diagnostic.normalized_top_level_keys))
        entries = diagnostic.normalized_fields or diagnostic.fields
        for entry in entries[:24]:
            keys = f"; keys: {', '.join(entry.keys)}" if entry.keys else ""
            st.caption(f"{entry.path}: {entry.json_type}{keys}")
    issues = _result_attr(result, "schema_validation_issues", ()) or (diagnostic.schema_issues if diagnostic else ())
    if issues:
        st.markdown("Schema validation details")
        for issue in issues[:12]:
            st.caption(
                f"{issue.path}: {issue.issue}; expected {issue.expected_type}; "
                f"received {issue.received_type}"
            )


def _section_counts(extract) -> dict[str, int]:
    return {
        "actors": len(extract.actors),
        "resources": len(extract.resources),
        "claims": len(extract.claims),
        "mechanisms": len(extract.mechanisms) + len(extract.mechanism_relationships),
        "assumptions": len(extract.assumptions),
        "risks": len(extract.risks),
        "terms": len(extract.glossary_terms),
        "citation references": _section_citation_count(extract),
    }


def _section_preview(extract) -> str:
    titles = []
    titles.extend(f"{actor.name} (p. {actor.page})" for actor in extract.actors[:2])
    titles.extend(f"{claim.statement} (p. {claim.page})" for claim in extract.claims[:2])
    return "; ".join(titles[:4])


def _section_citation_count(extract) -> int:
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


def _chunk_by_id(chunk_id: str):
    for chunk in st.session_state.get("document_chunks") or []:
        if chunk.id == chunk_id:
            return chunk
    return None


def _page_range_label(pages: list[int]) -> str:
    if not pages:
        return "pages unavailable"
    if len(pages) == 1:
        return f"p. {pages[0]}"
    return f"pp. {min(pages)}-{max(pages)}"


def _failed_chunk_ids() -> list[str]:
    return [
        _result_attr(result, "chunk_id", "")
        for result in st.session_state.get("section_map_results") or []
        if _result_attr(result, "chunk_id", "") and not _result_passed(result)
    ]


def _retry_failed_label(failed_chunks: list[str]) -> str:
    if len(failed_chunks) == 1:
        chunk = _chunk_by_id(failed_chunks[0])
        return f"Retry failed section ({_page_range_label(chunk.pages if chunk else [])})"
    return f"Retry {len(failed_chunks)} failed sections"


def _render_fixture() -> None:
    try:
        briefing = load_validated_fixture(FIXTURE_PATH, MINIMAL_PDF_PATH)
        render_briefing(briefing)
    except (PDFValidationError, BriefingValidationError) as exc:
        st.error(str(exc))


def _ensure_session_defaults() -> None:
    st.session_state.setdefault("extracted_document", None)
    st.session_state.setdefault("document_chunks", [])
    st.session_state.setdefault("document_hash", None)
    st.session_state.setdefault("extraction_status", None)
    st.session_state.setdefault("uploaded_file_key", None)
    st.session_state.setdefault("analysis_cache_key", None)
    st.session_state.setdefault("analysis_result", None)
    st.session_state.setdefault("analysis_error", None)
    st.session_state.setdefault("section_map_results", [])
    st.session_state.setdefault("merged_analysis", None)
    st.session_state.setdefault("analysis_status", None)
    st.session_state.setdefault("confirm_replace_analysis", False)
    st.session_state.setdefault("required_chunk_count", 0)
    st.session_state.setdefault("briefing", None)
    st.session_state.setdefault("briefing_result", None)
    st.session_state.setdefault("synthesis_status", None)
    st.session_state.setdefault("synthesis_error", None)
    st.session_state.setdefault("synthesis_cache_key", None)
    st.session_state.setdefault("synthesis_running", False)
    st.session_state.setdefault("synthesis_finish_reason", None)
    st.session_state.setdefault("synthesis_prompt_tokens", None)
    st.session_state.setdefault("synthesis_completion_tokens", None)
    st.session_state.setdefault("synthesis_total_tokens", None)
    st.session_state.setdefault("synthesis_state_version", None)
    st.session_state.setdefault("synthesis_contract_version", None)
    st.session_state.setdefault("synthesis_build_fingerprint", None)
    st.session_state.setdefault("synthesis_initial_kimi_calls", 0)
    st.session_state.setdefault("synthesis_automatic_kimi_retries", 0)
    st.session_state.setdefault("synthesis_validation_repairs", 0)
    st.session_state.setdefault("synthesis_attempt", None)
    st.session_state.setdefault("synthesis_attempt_history", [])
    _clear_incompatible_analysis_state()
    _clear_incompatible_synthesis_state()
    st.session_state.setdefault("analysis_state_version", ANALYSIS_STATE_VERSION)


def _upload_key(uploaded_file) -> str:
    return f"{uploaded_file.name}:{getattr(uploaded_file, 'size', 0)}"


def _clear_stale_upload_state(uploaded_file) -> None:
    if uploaded_file is None:
        return
    current_key = _upload_key(uploaded_file)
    if st.session_state.get("uploaded_file_key") not in (None, current_key):
        _clear_extraction_state()


def _clear_extraction_state() -> None:
    st.session_state["extracted_document"] = None
    st.session_state["document_chunks"] = []
    st.session_state["document_hash"] = None
    st.session_state["extraction_status"] = None
    st.session_state["uploaded_file_key"] = None
    st.session_state["analysis_cache_key"] = None
    st.session_state["analysis_result"] = None
    st.session_state["analysis_error"] = None
    st.session_state["section_map_results"] = []
    st.session_state["merged_analysis"] = None
    st.session_state["analysis_status"] = None
    st.session_state["confirm_replace_analysis"] = False
    st.session_state["required_chunk_count"] = 0
    st.session_state["briefing"] = None
    st.session_state["briefing_result"] = None
    st.session_state["synthesis_status"] = None
    st.session_state["synthesis_error"] = None
    st.session_state["synthesis_cache_key"] = None
    st.session_state["synthesis_running"] = False
    _clear_synthesis_metadata()


def _clear_analysis_state() -> None:
    st.session_state["analysis_cache_key"] = None
    st.session_state["analysis_result"] = None
    st.session_state["analysis_error"] = None
    st.session_state["section_map_results"] = []
    st.session_state["merged_analysis"] = None
    st.session_state["analysis_status"] = None
    st.session_state["confirm_replace_analysis"] = False
    st.session_state["briefing"] = None
    st.session_state["briefing_result"] = None
    st.session_state["synthesis_status"] = None
    st.session_state["synthesis_error"] = None
    st.session_state["synthesis_cache_key"] = None
    st.session_state["synthesis_running"] = False
    _clear_synthesis_metadata()
    st.session_state["analysis_state_version"] = ANALYSIS_STATE_VERSION


def _clear_incompatible_analysis_state() -> None:
    results = st.session_state.get("section_map_results") or []
    has_analysis = bool(results) or st.session_state.get("merged_analysis") is not None
    if has_analysis and st.session_state.get("analysis_state_version") != ANALYSIS_STATE_VERSION:
        _clear_analysis_state()
        return
    if results and any(_result_attr(result, "chunk_id", None) is None for result in results):
        _clear_analysis_state()


def _result_attr(result, name: str, default):
    return getattr(result, name, default)


def _result_passed(result) -> bool:
    try:
        return bool(getattr(result, "passed"))
    except Exception:
        return False


def _analysis_ready_for_synthesis() -> bool:
    analysis_result = st.session_state.get("analysis_result")
    map_results = analysis_result.map_results if analysis_result is not None else st.session_state.get("section_map_results") or []
    required_count = (
        analysis_result.required_chunk_count
        if analysis_result is not None
        else int(st.session_state.get("required_chunk_count") or len(map_results))
    )
    return (
        bool(map_results)
        and len(map_results) == required_count
        and all(_result_passed(result) for result in map_results)
        and st.session_state.get("analysis_status") == "ready_for_synthesis"
    )


def _render_development_build_info() -> None:
    with st.expander("Development build info", expanded=False):
        st.caption(f"build: {_build_identifier()}")
        st.caption(f"analysis state version: {ANALYSIS_STATE_VERSION}")
        st.caption(f"synthesis state version: {SYNTHESIS_STATE_VERSION}")
        st.caption(f"analysis status: {st.session_state.get('analysis_status') or 'not run'}")
        st.caption(f"synthesis status: {st.session_state.get('synthesis_status') or 'not run'}")
        st.caption(f"initial Kimi calls: {st.session_state.get('synthesis_initial_kimi_calls') or 0}")
        st.caption(f"automatic Kimi retries: {st.session_state.get('synthesis_automatic_kimi_retries') or 0}")
        st.caption(f"validation repairs: {st.session_state.get('synthesis_validation_repairs') or 0}")
        attempt = st.session_state.get("synthesis_attempt") or {}
        if attempt:
            st.caption(f"synthesis attempt ID: {attempt.get('attempt_id')}")
            st.caption(f"synthesis terminal stage: {attempt.get('terminal_stage') or 'not run'}")
            st.caption(f"synthesis attempt status: {attempt.get('status') or 'not run'}")
            if attempt.get("sanitized_error"):
                st.caption(f"synthesis sanitized error: {attempt.get('sanitized_error')}")
        if st.session_state.get("synthesis_finish_reason") is not None:
            st.caption(f"synthesis finish reason: {st.session_state.get('synthesis_finish_reason')}")
        usage = {
            "prompt_tokens": st.session_state.get("synthesis_prompt_tokens"),
            "completion_tokens": st.session_state.get("synthesis_completion_tokens"),
            "total_tokens": st.session_state.get("synthesis_total_tokens"),
        }
        if any(value is not None for value in usage.values()):
            st.caption(
                "synthesis token usage: "
                f"prompt={usage['prompt_tokens'] or 'unknown'}, "
                f"completion={usage['completion_tokens'] or 'unknown'}, "
                f"total={usage['total_tokens'] or 'unknown'}"
            )
        provenance = _runtime_provenance()
        st.caption(f"runtime pid: {provenance['pid']}")
        st.caption(f"runtime executable: {provenance['executable']}")
        st.caption(f"runtime cwd: {provenance['cwd']}")
        st.caption(f"app.py path: {provenance['app_path']}")
        st.caption(f"app.py sha256: {provenance['app_sha256']}")
        st.caption(f"synthesis.py path: {provenance['synthesis_path']}")
        st.caption(f"synthesis.py sha256: {provenance['synthesis_sha256']}")
        st.caption(f"aiand.py path: {provenance['aiand_path']}")
        st.caption(f"aiand.py sha256: {provenance['aiand_sha256']}")


def _store_synthesis_metadata(result) -> None:
    st.session_state["synthesis_state_version"] = SYNTHESIS_STATE_VERSION
    st.session_state["synthesis_contract_version"] = getattr(result, "synthesis_contract_version", None)
    st.session_state["synthesis_build_fingerprint"] = _runtime_fingerprint()
    st.session_state["synthesis_initial_kimi_calls"] = getattr(result, "initial_kimi_calls", 1)
    st.session_state["synthesis_automatic_kimi_retries"] = getattr(result, "automatic_kimi_retries", 0)
    st.session_state["synthesis_validation_repairs"] = getattr(result, "validation_repairs", 0)
    st.session_state["synthesis_finish_reason"] = getattr(result, "finish_reason", None)
    st.session_state["synthesis_prompt_tokens"] = getattr(result, "prompt_tokens", None)
    st.session_state["synthesis_completion_tokens"] = getattr(result, "completion_tokens", None)
    st.session_state["synthesis_total_tokens"] = getattr(result, "total_tokens", None)
    _complete_synthesis_attempt(
        status="completed",
        terminal_stage="completed",
        finish_reason=getattr(result, "finish_reason", None),
        prompt_tokens=getattr(result, "prompt_tokens", None),
        completion_tokens=getattr(result, "completion_tokens", None),
        total_tokens=getattr(result, "total_tokens", None),
    )


def _store_synthesis_error_metadata(exc: Exception) -> None:
    st.session_state["synthesis_state_version"] = SYNTHESIS_STATE_VERSION
    st.session_state["synthesis_contract_version"] = SYNTHESIS_CONTRACT_VERSION
    st.session_state["synthesis_build_fingerprint"] = _runtime_fingerprint()
    st.session_state["synthesis_initial_kimi_calls"] = max(1, int(st.session_state.get("synthesis_initial_kimi_calls") or 0))
    st.session_state["synthesis_automatic_kimi_retries"] = 0
    st.session_state["synthesis_validation_repairs"] = 0
    st.session_state["synthesis_finish_reason"] = getattr(exc, "finish_reason", None)
    st.session_state["synthesis_prompt_tokens"] = getattr(exc, "prompt_tokens", None)
    st.session_state["synthesis_completion_tokens"] = getattr(exc, "completion_tokens", None)
    st.session_state["synthesis_total_tokens"] = getattr(exc, "total_tokens", None)
    _complete_synthesis_attempt(
        status="failed",
        terminal_stage=getattr(exc, "stage", type(exc).__name__),
        sanitized_error=sanitize_synthesis_error(exc),
        finish_reason=getattr(exc, "finish_reason", None),
        prompt_tokens=getattr(exc, "prompt_tokens", None),
        completion_tokens=getattr(exc, "completion_tokens", None),
        total_tokens=getattr(exc, "total_tokens", None),
    )


def _clear_synthesis_metadata() -> None:
    st.session_state["synthesis_state_version"] = None
    st.session_state["synthesis_contract_version"] = None
    st.session_state["synthesis_build_fingerprint"] = None
    st.session_state["synthesis_initial_kimi_calls"] = 0
    st.session_state["synthesis_automatic_kimi_retries"] = 0
    st.session_state["synthesis_validation_repairs"] = 0
    st.session_state["synthesis_finish_reason"] = None
    st.session_state["synthesis_prompt_tokens"] = None
    st.session_state["synthesis_completion_tokens"] = None
    st.session_state["synthesis_total_tokens"] = None
    st.session_state["synthesis_attempt"] = None


def _assert_valid_synthesis_accounting() -> None:
    if st.session_state.get("synthesis_contract_version") != SYNTHESIS_CONTRACT_VERSION:
        raise RuntimeError("internal-state error: synthesis contract mismatch")
    if st.session_state.get("synthesis_initial_kimi_calls") != 1:
        raise RuntimeError("internal-state error: invalid Kimi initial-call count")
    if st.session_state.get("synthesis_automatic_kimi_retries") != 0:
        raise RuntimeError("internal-state error: unexpected Kimi retry count")
    if st.session_state.get("synthesis_validation_repairs") != 0:
        raise RuntimeError("internal-state error: unexpected synthesis validation repair count")


def _start_synthesis_attempt(document_hash: str) -> None:
    attempt = {
        "attempt_id": f"syn_{uuid.uuid4().hex[:12]}",
        "document_hash": document_hash,
        "synthesis_contract_version": SYNTHESIS_CONTRACT_VERSION,
        "runtime_fingerprint": _runtime_fingerprint(),
        "initial_kimi_calls": 1,
        "automatic_kimi_retries": 0,
        "validation_repairs": 0,
        "terminal_stage": "provider_call",
        "sanitized_error": None,
        "finish_reason": None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
        "status": "running",
    }
    st.session_state["synthesis_attempt"] = attempt
    st.session_state.setdefault("synthesis_attempt_history", [])
    st.session_state["synthesis_initial_kimi_calls"] = 1
    st.session_state["synthesis_automatic_kimi_retries"] = 0
    st.session_state["synthesis_validation_repairs"] = 0
    st.session_state["synthesis_contract_version"] = SYNTHESIS_CONTRACT_VERSION
    st.session_state["synthesis_build_fingerprint"] = attempt["runtime_fingerprint"]


def _complete_synthesis_attempt(
    *,
    status: str,
    terminal_stage: str,
    sanitized_error: str | None = None,
    finish_reason: str | None = None,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    total_tokens: int | None = None,
) -> None:
    attempt = dict(st.session_state.get("synthesis_attempt") or {})
    if not attempt:
        attempt = {
            "attempt_id": f"syn_{uuid.uuid4().hex[:12]}",
            "document_hash": st.session_state.get("document_hash") or "",
            "synthesis_contract_version": SYNTHESIS_CONTRACT_VERSION,
            "runtime_fingerprint": _runtime_fingerprint(),
            "initial_kimi_calls": int(st.session_state.get("synthesis_initial_kimi_calls") or 0),
            "automatic_kimi_retries": int(st.session_state.get("synthesis_automatic_kimi_retries") or 0),
            "validation_repairs": int(st.session_state.get("synthesis_validation_repairs") or 0),
        }
    attempt.update(
        {
            "terminal_stage": terminal_stage,
            "sanitized_error": sanitized_error,
            "finish_reason": finish_reason,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "status": status,
        }
    )
    st.session_state["synthesis_attempt"] = attempt
    history = list(st.session_state.get("synthesis_attempt_history") or [])
    history = [item for item in history if item.get("attempt_id") != attempt.get("attempt_id")]
    history.append(dict(attempt))
    st.session_state["synthesis_attempt_history"] = history


def _clear_incompatible_synthesis_state() -> None:
    has_briefing = st.session_state.get("briefing") is not None or st.session_state.get("briefing_result") is not None
    has_synthesis = has_briefing or st.session_state.get("synthesis_cache_key") is not None
    if not has_synthesis:
        return
    current_fingerprint = _runtime_fingerprint()
    if (
        st.session_state.get("synthesis_state_version") != SYNTHESIS_STATE_VERSION
        or st.session_state.get("synthesis_contract_version") != SYNTHESIS_CONTRACT_VERSION
        or st.session_state.get("synthesis_build_fingerprint") != current_fingerprint
        or st.session_state.get("synthesis_validation_repairs", 0) != 0
        or st.session_state.get("synthesis_automatic_kimi_retries", 0) != 0
    ):
        st.session_state["briefing"] = None
        st.session_state["briefing_result"] = None
        st.session_state["synthesis_status"] = "failed"
        st.session_state["synthesis_error"] = "internal-state error: stale or incompatible synthesis state was cleared"
        st.session_state["synthesis_cache_key"] = None
        _clear_synthesis_metadata()


def _runtime_provenance() -> dict[str, str]:
    app_path = Path(__file__).resolve()
    synthesis_path = Path(inspect.getsourcefile(synthesis_module) or synthesis_module.__file__).resolve()
    aiand_path = Path(inspect.getsourcefile(aiand_module) or aiand_module.__file__).resolve()
    return {
        "pid": str(os.getpid()),
        "executable": sys.executable,
        "cwd": str(Path.cwd()),
        "app_path": str(app_path),
        "app_sha256": _file_sha256(app_path),
        "synthesis_path": str(synthesis_path),
        "synthesis_sha256": _file_sha256(synthesis_path),
        "aiand_path": str(aiand_path),
        "aiand_sha256": _file_sha256(aiand_path),
    }


def _runtime_fingerprint() -> str:
    provenance = _runtime_provenance()
    payload = "|".join(
        [
            SYNTHESIS_CONTRACT_VERSION,
            provenance["app_sha256"],
            provenance["synthesis_sha256"],
            provenance["aiand_sha256"],
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except Exception:
        return "unavailable"


def _build_identifier() -> str:
    commit = _git_output(["git", "rev-parse", "--short", "HEAD"]) or "unknown"
    dirty = _git_output(["git", "status", "--short"])
    suffix = " + uncommitted changes" if dirty else ""
    return commit + suffix


def _build_commit() -> str:
    return _git_output(["git", "rev-parse", "--short", "HEAD"]) or "unknown"


def _git_output(command: list[str]) -> str | None:
    try:
        completed = subprocess.run(
            command,
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=2,
        )
    except Exception:
        return None
    return completed.stdout.strip()


if __name__ == "__main__":
    main()
