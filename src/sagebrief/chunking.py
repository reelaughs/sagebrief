from __future__ import annotations

from .models import PageText, TextChunk


DEFAULT_MAX_CHUNK_CHARS = 6_000


def build_page_chunks(
    pages: list[PageText], *, max_chars: int = DEFAULT_MAX_CHUNK_CHARS
) -> list[TextChunk]:
    if max_chars < 500:
        raise ValueError("max_chars must be at least 500")

    chunks: list[TextChunk] = []
    current_pages: list[int] = []
    current_parts: list[str] = []

    def flush() -> None:
        if not current_parts:
            return
        text = "\n\n".join(current_parts)
        chunks.append(
            TextChunk(
                id=f"chunk_{len(chunks) + 1:03d}",
                pages=list(current_pages),
                text=text,
                char_count=len(text),
            )
        )
        current_pages.clear()
        current_parts.clear()

    for page in pages:
        marked_text = f"[[page {page.page}]]\n{page.text.strip()}"
        if len(marked_text) > max_chars:
            flush()
            for segment in _split_long_page(page, max_chars):
                chunks.append(segment.model_copy(update={"id": f"chunk_{len(chunks) + 1:03d}"}))
            continue

        projected = len("\n\n".join([*current_parts, marked_text]))
        if current_parts and projected > max_chars:
            flush()
        current_parts.append(marked_text)
        current_pages.append(page.page)

    flush()
    return chunks


def _split_long_page(page: PageText, max_chars: int) -> list[TextChunk]:
    marker = f"[[page {page.page}]]\n"
    available = max_chars - len(marker)
    text = page.text.strip()
    if available < 100:
        raise ValueError("max_chars is too small for page markers")

    chunks: list[TextChunk] = []
    start = 0
    while start < len(text):
        segment_text = text[start : start + available]
        marked_text = marker + segment_text
        chunks.append(
            TextChunk(id="chunk_000", pages=[page.page], text=marked_text, char_count=len(marked_text))
        )
        start += available
    return chunks
