from __future__ import annotations

import pytest

from sagebrief.chunking import build_page_chunks
from sagebrief.pdf import PDFValidationError, extract_pdf_pages


def test_small_text_pdf_extracts_ordered_page_text(fixtures_dir):
    extracted = extract_pdf_pages(fixtures_dir / "minimal.pdf")

    assert extracted.filename == "minimal.pdf"
    assert extracted.page_count == 2
    assert [page.page for page in extracted.pages] == [1, 2]
    assert "The issuer creates tokens" in extracted.pages[0].text
    assert "Users redeem tokens" in extracted.pages[1].text


def test_non_pdf_is_rejected(tmp_path):
    text_file = tmp_path / "not-a-pdf.txt"
    text_file.write_text("hello", encoding="utf-8")

    with pytest.raises(PDFValidationError, match="PDF"):
        extract_pdf_pages(text_file)


def test_empty_pdf_is_rejected(tmp_path):
    fitz = pytest.importorskip("fitz")
    path = tmp_path / "empty.pdf"
    doc = fitz.open()
    doc.new_page()
    doc.save(path)
    doc.close()

    with pytest.raises(PDFValidationError, match="no extractable text"):
        extract_pdf_pages(path)


def test_size_limit_is_rejected_before_opening():
    with pytest.raises(PDFValidationError, match="20 MB"):
        extract_pdf_pages(b"%PDF-1.7\n" + (b"x" * 100), filename="large.pdf", max_bytes=10)


def test_character_limit_is_rejected(fixtures_dir):
    with pytest.raises(PDFValidationError, match="120,000"):
        extract_pdf_pages(fixtures_dir / "minimal.pdf", max_chars=10)


def test_chunks_preserve_page_markers(fixtures_dir):
    extracted = extract_pdf_pages(fixtures_dir / "minimal.pdf")
    chunks = build_page_chunks(extracted.pages, max_chars=800)

    assert chunks
    assert chunks[0].text.startswith("[[page 1]]")
    assert any("[[page 2]]" in chunk.text for chunk in chunks)
