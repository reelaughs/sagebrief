from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sagebrief.chunking import build_page_chunks
from sagebrief.pdf import PDFValidationError, extract_pdf_pages
from sagebrief.ui.render import render_briefing
from sagebrief.validation import BriefingValidationError, validate_briefing_payload


FIXTURE_PATH = ROOT / "tests" / "fixtures" / "valid_briefing.json"
MINIMAL_PDF_PATH = ROOT / "tests" / "fixtures" / "minimal.pdf"


def _load_fixture_payload() -> dict:
    with FIXTURE_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


st.set_page_config(page_title="SageBrief", page_icon=None, layout="wide")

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
    <div class="sage-subtitle">Turn a paper into a meeting-ready briefing—with actors, mechanisms, risks, questions, and page-linked evidence.</div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("**Document check**")
    st.caption("PDF only. Maximum upload size: 20 MB.")
    uploaded = st.file_uploader(
        "PDF (max 20 MB)",
        type=["pdf"],
        help="SageBrief accepts one selectable-text PDF up to 20 MB.",
    )
    generate = st.button("Validate PDF", disabled=uploaded is None)

    if generate and uploaded is not None:
        try:
            extracted = extract_pdf_pages(uploaded.getvalue(), filename=uploaded.name)
            chunks = build_page_chunks(extracted.pages)
            st.success(f"{extracted.page_count} pages, {len(chunks)} chunk(s)")
        except PDFValidationError as exc:
            st.error(str(exc))
            with st.expander("Technical detail"):
                st.exception(exc)

try:
    fixture_doc = extract_pdf_pages(MINIMAL_PDF_PATH)
    briefing = validate_briefing_payload(
        _load_fixture_payload(),
        pages=fixture_doc.pages,
        filename=fixture_doc.filename,
        page_count=fixture_doc.page_count,
    )
    render_briefing(briefing)
except (PDFValidationError, BriefingValidationError) as exc:
    st.error(str(exc))
    with st.expander("Technical detail"):
        st.exception(exc)
