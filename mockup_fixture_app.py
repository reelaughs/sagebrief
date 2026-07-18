from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from app import _render_page_style
from sagebrief.pdf import PDFValidationError
from sagebrief.pipeline import load_validated_fixture
from sagebrief.ui.render import render_briefing
from sagebrief.validation import BriefingValidationError


FIXTURE_PATH = ROOT / "tests" / "fixtures" / "valid_briefing.json"
MINIMAL_PDF_PATH = ROOT / "tests" / "fixtures" / "minimal.pdf"


def main() -> None:
    st.set_page_config(page_title="SageBrief Mockup", page_icon=None, layout="wide")
    _render_page_style()
    st.caption("Fixture mockup - deterministic UI baseline")
    try:
        briefing = load_validated_fixture(FIXTURE_PATH, MINIMAL_PDF_PATH)
        render_briefing(briefing, is_fixture=True)
    except (PDFValidationError, BriefingValidationError) as exc:
        st.error(str(exc))


if __name__ == "__main__":
    main()
