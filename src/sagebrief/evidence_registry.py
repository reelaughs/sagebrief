from __future__ import annotations

import re
from dataclasses import dataclass

from .chunking import chunk_page_text_map
from .models import TextChunk


MAX_PASSAGE_CHARS = 700
MIN_PASSAGE_CHARS = 12


@dataclass(frozen=True)
class EvidencePassage:
    evidence_id: str
    page: int
    text: str
    start_offset: int
    end_offset: int


def build_evidence_registry(chunk: TextChunk) -> list[EvidencePassage]:
    passages: list[EvidencePassage] = []
    for page in chunk.pages:
        page_text = chunk_page_text_map(chunk).get(page, "")
        for start, end, text in _page_passages(page_text):
            passages.append(
                EvidencePassage(
                    evidence_id=f"evidence_{chunk.id}_{len(passages) + 1:04d}",
                    page=page,
                    text=text,
                    start_offset=start,
                    end_offset=end,
                )
            )
    return passages


def registry_by_id(registry: list[EvidencePassage]) -> dict[str, EvidencePassage]:
    return {passage.evidence_id: passage for passage in registry}


def _page_passages(page_text: str) -> list[tuple[int, int, str]]:
    passages: list[tuple[int, int, str]] = []
    for paragraph_match in re.finditer(r"\S(?:.*?\S)?(?=\n{2,}|\Z)", page_text, flags=re.DOTALL):
        paragraph = paragraph_match.group(0)
        paragraph_start = paragraph_match.start()
        spans = _sentence_spans(paragraph)
        if not spans:
            spans = [(0, len(paragraph))]
        for start, end in spans:
            absolute_start = paragraph_start + start
            absolute_end = paragraph_start + end
            text = page_text[absolute_start:absolute_end].strip()
            if len(text) < MIN_PASSAGE_CHARS:
                continue
            if len(text) > MAX_PASSAGE_CHARS:
                passages.extend(_split_long_passage(page_text, absolute_start, absolute_end))
            else:
                trimmed_start = absolute_start + len(page_text[absolute_start:absolute_end]) - len(
                    page_text[absolute_start:absolute_end].lstrip()
                )
                trimmed_end = absolute_end - (len(page_text[absolute_start:absolute_end]) - len(
                    page_text[absolute_start:absolute_end].rstrip()
                ))
                passages.append((trimmed_start, trimmed_end, text))
    return passages


def _sentence_spans(paragraph: str) -> list[tuple[int, int]]:
    boundaries = [0]
    for match in re.finditer(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])|(?<=:)\s+(?=[A-Z0-9(\[])", paragraph):
        boundaries.append(match.end())
    boundaries.append(len(paragraph))
    spans: list[tuple[int, int]] = []
    for start, end in zip(boundaries, boundaries[1:]):
        text = paragraph[start:end].strip()
        if text:
            spans.append((start, end))
    if len(spans) <= 1:
        return []
    return spans


def _split_long_passage(page_text: str, start: int, end: int) -> list[tuple[int, int, str]]:
    passages: list[tuple[int, int, str]] = []
    current_start = start
    while current_start < end:
        window_end = min(end, current_start + MAX_PASSAGE_CHARS)
        if window_end < end:
            split_at = page_text.rfind("; ", current_start, window_end)
            if split_at <= current_start:
                split_at = page_text.rfind(", ", current_start, window_end)
            if split_at <= current_start:
                split_at = page_text.rfind(" ", current_start, window_end)
            if split_at > current_start:
                window_end = split_at + 1
        text = page_text[current_start:window_end].strip()
        if len(text) >= MIN_PASSAGE_CHARS:
            trimmed_start = current_start + len(page_text[current_start:window_end]) - len(
                page_text[current_start:window_end].lstrip()
            )
            trimmed_end = window_end - (len(page_text[current_start:window_end]) - len(
                page_text[current_start:window_end].rstrip()
            ))
            passages.append((trimmed_start, trimmed_end, text))
        current_start = window_end
    return passages
