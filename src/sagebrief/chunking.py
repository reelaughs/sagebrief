from __future__ import annotations

import re
from collections.abc import Iterable

from .models import PageText, TextChunk


DEFAULT_TARGET_CHUNK_CHARS = 8_000
DEFAULT_MAX_CHUNK_CHARS = 10_000
MIN_CHUNK_CHARS = 500


def build_page_chunks(
    pages: list[PageText],
    *,
    target_chars: int = DEFAULT_TARGET_CHUNK_CHARS,
    max_chars: int = DEFAULT_MAX_CHUNK_CHARS,
) -> list[TextChunk]:
    """Build deterministic chunks while preserving one-based PDF page numbers."""
    if max_chars < MIN_CHUNK_CHARS:
        raise ValueError("max_chars must be at least 500")
    if target_chars < MIN_CHUNK_CHARS:
        raise ValueError("target_chars must be at least 500")
    target_chars = min(target_chars, max_chars)

    chunks: list[TextChunk] = []
    current_segments: list[tuple[int, str]] = []

    def flush() -> None:
        if not current_segments:
            return
        text = _format_chunk_text(current_segments)
        chunks.append(
            TextChunk(
                id=f"chunk_{len(chunks) + 1:03d}",
                pages=_unique_pages(page for page, _ in current_segments),
                text=text,
                char_count=len(text),
            )
        )
        current_segments.clear()

    for page in pages:
        for segment in _page_segments(page, max_chars):
            if not segment.strip():
                continue
            candidate = [*current_segments, (page.page, segment)]
            if current_segments and len(_format_chunk_text(candidate)) > max_chars:
                flush()
                candidate = [(page.page, segment)]
            if len(_format_chunk_text(candidate)) > max_chars:
                flush()
                for piece in _split_to_size(segment, _available_segment_chars(page.page, max_chars)):
                    current_segments.append((page.page, piece))
                    flush()
                continue
            current_segments.append((page.page, segment))
            if len(_format_chunk_text(current_segments)) >= target_chars:
                flush()

    flush()
    return chunks


def build_semantic_page_chunks(
    pages: list[PageText],
    *,
    target_chars: int = DEFAULT_TARGET_CHUNK_CHARS,
    max_chars: int = DEFAULT_MAX_CHUNK_CHARS,
) -> list[TextChunk]:
    """Build extraction chunks while retaining metadata-only pages in the document model."""
    semantic_pages = [page for page in pages if not is_metadata_only_page(page)]
    if not semantic_pages:
        return build_page_chunks(pages, target_chars=target_chars, max_chars=max_chars)
    return build_page_chunks(semantic_pages, target_chars=target_chars, max_chars=max_chars)


def is_metadata_only_page(page: PageText) -> bool:
    text = page.text.strip()
    if not text:
        return True
    words = re.findall(r"[A-Za-z0-9]+", text)
    if len(words) <= 12 and len(text) <= 160:
        return True
    return False


def _page_segments(page: PageText, max_chars: int) -> list[str]:
    text = page.text.strip()
    if not text:
        return []
    if len(_format_chunk_text([(page.page, text)])) <= max_chars:
        return [text]

    segments: list[str] = []
    current_parts: list[str] = []
    for block in _text_blocks(text):
        candidate = "\n\n".join([*current_parts, block])
        if current_parts and len(_format_chunk_text([(page.page, candidate)])) > max_chars:
            segments.append("\n\n".join(current_parts))
            current_parts = []
        if len(_format_chunk_text([(page.page, block)])) > max_chars:
            if current_parts:
                segments.append("\n\n".join(current_parts))
                current_parts = []
            segments.extend(_split_to_size(block, _available_segment_chars(page.page, max_chars)))
        else:
            current_parts.append(block)
    if current_parts:
        segments.append("\n\n".join(current_parts))
    return segments


def _text_blocks(text: str) -> list[str]:
    blocks = [block.strip() for block in re.split(r"\n{2,}", text) if block.strip()]
    if len(blocks) > 1:
        return _split_on_heading_blocks(blocks)
    return blocks or [text]


def _split_on_heading_blocks(blocks: list[str]) -> list[str]:
    grouped: list[str] = []
    current: list[str] = []
    for block in blocks:
        if current and _looks_like_heading(block):
            grouped.append("\n\n".join(current))
            current = [block]
        else:
            current.append(block)
    if current:
        grouped.append("\n\n".join(current))
    return grouped


def _looks_like_heading(block: str) -> bool:
    first_line = block.splitlines()[0].strip()
    if len(first_line) > 90:
        return False
    if re.fullmatch(r"(\d+(\.\d+)*\.?|[A-Z])\s+.+", first_line):
        return True
    letters = [char for char in first_line if char.isalpha()]
    return bool(letters) and first_line == first_line.upper()


def _split_to_size(text: str, max_chars: int) -> list[str]:
    if max_chars < 100:
        raise ValueError("max_chars is too small for page markers")
    pieces: list[str] = []
    remaining = text.strip()
    while len(remaining) > max_chars:
        split_at = _best_split_index(remaining, max_chars)
        pieces.append(remaining[:split_at].strip())
        remaining = remaining[split_at:].strip()
    if remaining:
        pieces.append(remaining)
    return pieces


def _best_split_index(text: str, max_chars: int) -> int:
    window = text[:max_chars]
    paragraph = window.rfind("\n\n")
    if paragraph >= max_chars // 2:
        return paragraph
    sentence = max(window.rfind(". "), window.rfind("? "), window.rfind("! "))
    if sentence >= max_chars // 2:
        return sentence + 1
    whitespace = window.rfind(" ")
    if whitespace >= max_chars // 2:
        return whitespace
    return max_chars


def _format_chunk_text(segments: list[tuple[int, str]]) -> str:
    parts: list[str] = []
    previous_page: int | None = None
    for page_number, text in segments:
        if page_number != previous_page:
            parts.append(f"[[page {page_number}]]")
        parts.append(text.strip())
        previous_page = page_number
    return "\n".join(parts).strip()


def chunk_page_text_map(chunk: TextChunk) -> dict[int, str]:
    pages: dict[int, list[str]] = {}
    current_page: int | None = None
    current_lines: list[str] = []

    def flush() -> None:
        nonlocal current_lines
        if current_page is None:
            return
        text = "\n".join(current_lines).strip()
        if text:
            pages.setdefault(current_page, []).append(text)
        current_lines = []

    for line in chunk.text.splitlines():
        match = re.fullmatch(r"\[\[page ([0-9]+)]]", line.strip())
        if match:
            flush()
            current_page = int(match.group(1))
            continue
        if current_page is not None:
            current_lines.append(line)
    flush()

    return {
        page: "\n".join(segments).strip()
        for page, segments in pages.items()
    }


def _available_segment_chars(page_number: int, max_chars: int) -> int:
    return max_chars - len(f"[[page {page_number}]]\n")


def _unique_pages(pages: Iterable[int]) -> list[int]:
    seen: set[int] = set()
    unique: list[int] = []
    for page in pages:
        if page in seen:
            continue
        seen.add(page)
        unique.append(page)
    return unique
