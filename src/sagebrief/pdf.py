from __future__ import annotations

import re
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
    if Path(display_name).suffix.lower() != ".pdf":
        raise PDFValidationError("Only PDF files are supported.")

    if isinstance(source, bytes):
        data = source
        size = len(data)
        if size > max_bytes:
            raise PDFValidationError("PDF exceeds the 20 MB size limit.")
        _validate_pdf_signature(data)
        try:
            doc = fitz.open(stream=data, filetype="pdf")
        except Exception as exc:
            raise PDFValidationError("This PDF appears malformed and could not be opened.") from exc
    else:
        path = Path(source)
        if path.suffix.lower() != ".pdf":
            raise PDFValidationError("Only PDF files are supported.")
        size = path.stat().st_size
        if size > max_bytes:
            raise PDFValidationError("PDF exceeds the 20 MB size limit.")
        with path.open("rb") as handle:
            _validate_pdf_signature(handle.read(1024))
        try:
            doc = fitz.open(path)
        except Exception as exc:
            raise PDFValidationError("This PDF appears malformed and could not be opened.") from exc

    with doc:
        if getattr(doc, "needs_pass", False) or getattr(doc, "is_encrypted", False):
            raise PDFValidationError(
                "This PDF is encrypted or password protected. Please upload an unlocked PDF."
            )
        if doc.page_count < 1:
            raise PDFValidationError("PDF has no pages.")
        if doc.page_count > max_pages:
            raise PDFValidationError("PDF exceeds the 60 page limit.")

        pages: list[PageText] = []
        for index in range(doc.page_count):
            try:
                text = doc.load_page(index).get_text("text")
            except Exception as exc:
                raise PDFValidationError("This PDF could not be read as selectable text.") from exc
            text = _canonical_page_text(text)
            pages.append(PageText(page=index + 1, text=text, char_count=len(text)))

    total_chars = sum(page.char_count for page in pages)
    if not _has_meaningful_text(pages):
        raise PDFValidationError(
            "This PDF does not contain meaningful selectable text. If it appears scanned, "
            "SageBrief currently requires a selectable-text PDF."
        )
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


def _validate_pdf_signature(data: bytes) -> None:
    if b"%PDF-" not in data[:1024]:
        raise PDFValidationError("Uploaded file content is not a valid PDF.")


def _canonical_page_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    lines = [re.sub(r"[ \t\f\v]+", " ", line).strip() for line in text.split("\n")]
    normalized = "\n".join(lines)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def _has_meaningful_text(pages: list[PageText]) -> bool:
    text = "\n".join(page.text for page in pages)
    return len(re.findall(r"[A-Za-z0-9]", text)) >= 20
