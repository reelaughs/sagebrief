from __future__ import annotations

import re
from dataclasses import dataclass

from .chunking import chunk_page_text_map
from .models import TextChunk


MAX_PASSAGE_CHARS = 700
MIN_PASSAGE_CHARS = 12
MAX_REQUEST_EVIDENCE_PASSAGES = 16
MAX_REQUEST_EVIDENCE_CHARS = 2_400

_HIGH_SIGNAL_TERMS = (
    "stablecoin",
    "stablecoins",
    "issuer",
    "issuers",
    "custodian",
    "custodians",
    "reserve",
    "reserves",
    "token",
    "tokens",
    "redemption",
    "redeem",
    "mint",
    "minting",
    "collateral",
    "backing",
    "cash",
    "fiat",
    "peg",
    "par",
    "liquidity",
    "market maker",
    "secondary market",
    "regulator",
    "regulation",
    "risk",
    "risks",
    "failure",
    "failures",
    "depeg",
    "run",
    "holders",
    "users",
)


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


def build_bounded_evidence_window(
    registry: list[EvidencePassage],
    *,
    max_passages: int = MAX_REQUEST_EVIDENCE_PASSAGES,
    max_chars: int = MAX_REQUEST_EVIDENCE_CHARS,
) -> list[EvidencePassage]:
    if max_passages < 1:
        raise ValueError("max_passages must be at least 1")
    if max_chars < MIN_PASSAGE_CHARS:
        raise ValueError("max_chars is too small for evidence passages")
    if len(registry) <= max_passages and sum(len(item.text) for item in registry) <= max_chars:
        return list(registry)

    selected: set[int] = set()
    used_chars = 0

    def add(index: int) -> bool:
        nonlocal used_chars
        if index in selected or len(selected) >= max_passages:
            return False
        passage_chars = len(registry[index].text)
        if selected and used_chars + passage_chars > max_chars:
            return False
        selected.add(index)
        used_chars += passage_chars
        return True

    seen_by_page: dict[int, int] = {}
    for index, passage in enumerate(registry):
        count = seen_by_page.get(passage.page, 0)
        if count < 2:
            add(index)
        seen_by_page[passage.page] = count + 1

    scored = sorted(
        ((_evidence_window_score(passage), index) for index, passage in enumerate(registry)),
        key=lambda item: (-item[0], item[1]),
    )
    for score, index in scored:
        if score <= 0:
            continue
        add(index)

    for index in range(len(registry)):
        if len(selected) >= max_passages:
            break
        add(index)

    if not selected and registry:
        selected.add(0)
    return [registry[index] for index in sorted(selected)]


def _evidence_window_score(passage: EvidencePassage) -> int:
    text = passage.text.casefold()
    score = 0
    for term in _HIGH_SIGNAL_TERMS:
        if " " in term:
            score += 3 * text.count(term)
        else:
            score += 2 * len(re.findall(rf"\b{re.escape(term)}\b", text))
    if re.search(r"\b(is|are|means|refers to|defined as)\b", text):
        score += 1
    if re.search(r"\b(because|therefore|when|if|depends on|supports|enables)\b", text):
        score += 1
    return score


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
