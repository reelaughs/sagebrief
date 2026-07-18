from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sagebrief.pdf import MAX_PDF_BYTES, PDFValidationError
from sagebrief.pipeline import extract_upload_to_pipeline, load_validated_fixture, store_extraction_state
from sagebrief.ui.render import render_briefing
from sagebrief.validation import BriefingValidationError


FIXTURE_PATH = ROOT / "tests" / "fixtures" / "valid_briefing.json"
MINIMAL_PDF_PATH = ROOT / "tests" / "fixtures" / "minimal.pdf"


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
        st.info("Extraction complete. AI briefing generation is the next stage.")
    elif show_fixture:
        _render_fixture()
    else:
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
            st.session_state["uploaded_file_key"] = _upload_key(uploaded)
            st.success("Extraction complete.")
        except PDFValidationError as exc:
            _clear_extraction_state()
            st.error(str(exc))

    return uploaded, show_fixture


def _render_extraction_summary(extracted_document, document_chunks: list) -> None:
    st.subheader("Extraction summary")
    columns = st.columns(5)
    columns[0].metric("Filename", extracted_document.filename)
    columns[1].metric("Pages", extracted_document.page_count)
    columns[2].metric("Characters", f"{extracted_document.total_character_count:,}")
    columns[3].metric("Chunks", len(document_chunks))
    columns[4].metric("Status", "Ready for analysis")


def _render_fixture() -> None:
    try:
        briefing = load_validated_fixture(FIXTURE_PATH, MINIMAL_PDF_PATH)
        render_briefing(briefing)
    except (PDFValidationError, BriefingValidationError) as exc:
        st.error(str(exc))


def _ensure_session_defaults() -> None:
    st.session_state.setdefault("extracted_document", None)
    st.session_state.setdefault("document_chunks", [])
    st.session_state.setdefault("extraction_status", None)
    st.session_state.setdefault("uploaded_file_key", None)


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
    st.session_state["extraction_status"] = None
    st.session_state["uploaded_file_key"] = None


if __name__ == "__main__":
    main()
