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

st.title("SageBrief")
st.caption("Source-grounded stablecoin briefing from one selectable-text PDF.")

uploaded = st.file_uploader("PDF", type=["pdf"])
generate = st.button("Generate briefing", disabled=uploaded is None)

if generate and uploaded is not None:
    try:
        extracted = extract_pdf_pages(uploaded.getvalue(), filename=uploaded.name)
        chunks = build_page_chunks(extracted.pages)

        st.progress(1.0, text="Stage 1 deterministic extraction and fixture validation complete.")
        st.success(f"Extracted {extracted.page_count} pages into {len(chunks)} bounded chunk(s).")

        if MINIMAL_PDF_PATH.exists():
            fixture_doc = extract_pdf_pages(MINIMAL_PDF_PATH)
            briefing = validate_briefing_payload(
                _load_fixture_payload(),
                pages=fixture_doc.pages,
                filename=fixture_doc.filename,
                page_count=fixture_doc.page_count,
            )
            render_briefing(briefing)
        else:
            st.info("Fixture PDF has not been generated yet. Run the Stage 1 test setup.")
    except (PDFValidationError, BriefingValidationError) as exc:
        st.error(str(exc))
        with st.expander("Technical detail"):
            st.exception(exc)
