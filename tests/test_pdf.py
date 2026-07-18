from __future__ import annotations

import re

import pytest

from sagebrief.chunking import build_page_chunks
from sagebrief.models import PageText
from sagebrief.pdf import PDFValidationError, extract_pdf_pages


def test_small_text_pdf_extracts_ordered_page_text(fixtures_dir):
    extracted = extract_pdf_pages(fixtures_dir / "minimal.pdf")

    assert extracted.filename == "minimal.pdf"
    assert extracted.page_count == 2
    assert [page.page for page in extracted.pages] == [1, 2]
    assert [page.page_number for page in extracted.pages] == [1, 2]
    assert "The issuer creates tokens" in extracted.pages[0].text
    assert "Users redeem tokens" in extracted.pages[1].text
    assert extracted.total_character_count == extracted.total_chars


def test_non_pdf_is_rejected(tmp_path):
    text_file = tmp_path / "not-a-pdf.txt"
    text_file.write_text("hello", encoding="utf-8")

    with pytest.raises(PDFValidationError, match="PDF"):
        extract_pdf_pages(text_file)


def test_pdf_extension_with_non_pdf_content_is_rejected():
    with pytest.raises(PDFValidationError, match="content|valid PDF"):
        extract_pdf_pages(b"not really a pdf", filename="fake.pdf")


def test_corrupt_pdf_is_rejected():
    with pytest.raises(PDFValidationError, match="malformed|opened"):
        extract_pdf_pages(b"%PDF-1.7\nbroken", filename="broken.pdf")


def test_password_protected_pdf_is_rejected(tmp_path):
    fitz = pytest.importorskip("fitz")
    path = tmp_path / "locked.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "This locked PDF has selectable text before encryption.")
    doc.save(
        path,
        encryption=fitz.PDF_ENCRYPT_AES_256,
        owner_pw="owner-secret",
        user_pw="user-secret",
        permissions=0,
    )
    doc.close()

    with pytest.raises(PDFValidationError, match="password|encrypted"):
        extract_pdf_pages(path)


def test_empty_pdf_is_rejected(tmp_path):
    fitz = pytest.importorskip("fitz")
    path = tmp_path / "empty.pdf"
    doc = fitz.open()
    doc.new_page()
    doc.save(path)
    doc.close()

    with pytest.raises(PDFValidationError, match="selectable-text|selectable text"):
        extract_pdf_pages(path)


def test_image_only_pdf_is_reported_as_scanned_like(tmp_path):
    fitz = pytest.importorskip("fitz")
    path = tmp_path / "image-only.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.draw_rect(fitz.Rect(72, 72, 200, 140), color=(0, 0, 0), fill=(0, 0, 0))
    doc.save(path)
    doc.close()

    with pytest.raises(PDFValidationError, match="scanned|selectable-text"):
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
    assert chunks[0].chunk_id == chunks[0].id
    assert chunks[0].page_start == min(chunks[0].pages)
    assert chunks[0].page_end == max(chunks[0].pages)


def test_chunk_ids_are_deterministic():
    first_page_text = "Alpha section.\n\n" + ("Reserve text. " * 220)
    second_page_text = "Beta section.\n\n" + ("Redemption text. " * 220)
    pages = [
        PageText(page=1, text=first_page_text, char_count=len(first_page_text)),
        PageText(page=2, text=second_page_text, char_count=len(second_page_text)),
    ]

    first = build_page_chunks(pages, target_chars=900, max_chars=1_200)
    second = build_page_chunks(pages, target_chars=900, max_chars=1_200)

    assert [chunk.id for chunk in first] == [chunk.id for chunk in second]
    assert [chunk.text for chunk in first] == [chunk.text for chunk in second]


def test_chunking_does_not_drop_text_across_chunks():
    source_text = "\n\n".join(
        [
            "1 Introduction",
            "Alpha " * 180,
            "2 Mechanism",
            "Beta " * 180,
            "3 Risks",
            "Gamma " * 180,
        ]
    ).strip()
    page = PageText(page=1, text=source_text, char_count=len(source_text))

    chunks = build_page_chunks([page], target_chars=700, max_chars=900)
    reconstructed = _without_page_markers("\n".join(chunk.text for chunk in chunks))

    assert _normalized(reconstructed) == _normalized(source_text)


def _without_page_markers(text: str) -> str:
    return re.sub(r"\[\[page \d+\]\]\n?", "", text)


def _normalized(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()
