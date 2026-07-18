from __future__ import annotations

from pathlib import Path

from .models import ExtractedDocument, PageText


MAX_PDF_BYTES = 20 * 1024 * 1024
MAX_PAGES = 60
MAX_EXTRACTED_CHARS = 120_000


class PDFValidationError(ValueError):
    """Raised when an uploaded PDF fails deterministic local checks."""


def extract_pdf_pages(
    source: bytes | str | Path,
    *,
    filename: str | None = None,
    max_bytes: int = MAX_PDF_BYTES,
    max_pages: int = MAX_PAGES,
    max_chars: int = MAX_EXTRACTED_CHARS,
) -> ExtractedDocument:
    fitz = _fitz()
    display_name = _display_name(source, filename)
    if not display_name.lower().endswith(".pdf"):
        raise PDFValidationError("Only PDF files are supported.")

    if isinstance(source, bytes):
        data = source
        size = len(data)
        if size > max_bytes:
            raise PDFValidationError("PDF exceeds the 20 MB size limit.")
        try:
            doc = fitz.open(stream=data, filetype="pdf")
        except Exception as exc:
            raise PDFValidationError("Could not open PDF.") from exc
    else:
        path = Path(source)
        if path.suffix.lower() != ".pdf":
            raise PDFValidationError("Only PDF files are supported.")
        size = path.stat().st_size
        if size > max_bytes:
            raise PDFValidationError("PDF exceeds the 20 MB size limit.")
        try:
            doc = fitz.open(path)
        except Exception as exc:
            raise PDFValidationError("Could not open PDF.") from exc

    with doc:
        if doc.page_count < 1:
            raise PDFValidationError("PDF has no pages.")
        if doc.page_count > max_pages:
            raise PDFValidationError("PDF exceeds the 60 page limit.")

        pages: list[PageText] = []
        for index in range(doc.page_count):
            text = doc.load_page(index).get_text("text")
            pages.append(PageText(page=index + 1, text=text, char_count=len(text)))

    total_chars = sum(page.char_count for page in pages)
    if total_chars == 0 or not any(page.text.strip() for page in pages):
        raise PDFValidationError("PDF has no extractable text.")
    if total_chars > max_chars:
        raise PDFValidationError("PDF exceeds the 120,000 extracted character limit.")

    return ExtractedDocument(
        filename=display_name,
        page_count=len(pages),
        total_chars=total_chars,
        pages=pages,
    )


def _fitz():
    try:
        import fitz
    except ModuleNotFoundError as exc:
        raise PDFValidationError("PyMuPDF is required for PDF extraction.") from exc
    return fitz


def _display_name(source: bytes | str | Path, filename: str | None) -> str:
    if filename:
        return Path(filename).name
    if isinstance(source, bytes):
        return "uploaded.pdf"
    return Path(source).name
