from __future__ import annotations

from sagebrief.pipeline import extract_upload_to_pipeline, store_extraction_state


def test_upload_pipeline_stores_session_state(fixtures_dir):
    pdf_bytes = (fixtures_dir / "minimal.pdf").read_bytes()

    result = extract_upload_to_pipeline(pdf_bytes, filename="minimal.pdf")
    session_state = {}
    store_extraction_state(session_state, result)

    assert result.document.filename == "minimal.pdf"
    assert result.document.page_count == 2
    assert result.chunk_count == len(result.chunks)
    assert session_state["extracted_document"] == result.document
    assert session_state["document_chunks"] == result.chunks
    assert session_state["extraction_status"] == "ready_for_analysis"
    assert session_state["briefing"] is None
