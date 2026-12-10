"""Split parsed sections into retrieval-sized passages."""

from __future__ import annotations

import re
from dataclasses import dataclass

_SENTENCE_END_RE = re.compile(r"(?<=[\.\!\?;])\s+")


@dataclass(frozen=True)
class Passage:
    passage_id: str
    doc_id: str
    source_url: str
    title: str
    heading: str
    text: str
    position: int


def _split_long(text: str, max_chars: int, overlap: int) -> list[str]:
    sentences = _SENTENCE_END_RE.split(text)
    chunks: list[str] = []
    current: list[str] = []
    length = 0
    for sentence in sentences:
        if current and length + len(sentence) + 1 > max_chars:
            chunks.append(" ".join(current))
            tail = " ".join(current)
            current = [tail[-overlap:]] if overlap > 0 and len(tail) > overlap else []
            length = sum(len(part) for part in current) + max(len(current) - 1, 0)
        current.append(sentence)
        length += len(sentence) + 1
    if current:
        chunks.append(" ".join(current))
    return [c for c in chunks if c.strip()]


def chunk_document(
    parsed,
    *,
    max_chars: int = 1200,
    overlap: int = 150,
) -> list[Passage]:
    """Group a document's paragraphs into passages of at most ``max_chars``."""
    passages: list[Passage] = []
    doc_id = parsed.identifier
    position = 0

    for section in parsed.sections:
        heading = " > ".join(section.heading_path)
        prefix = f"{heading}: " if heading else ""
        budget = max_chars - len(prefix)
        buffer: list[str] = []
        length = 0

        def emit(parts: list[str]) -> None:
            nonlocal position
            text = " ".join(parts)
            if text.strip():
                passages.append(
                    Passage(
                        passage_id=f"{doc_id}-{position}",
                        doc_id=doc_id,
                        source_url=parsed.source_url,
                        title=parsed.title,
                        heading=heading,
                        text=f"{prefix}{text}" if prefix else text,
                        position=position,
                    )
                )
                position += 1

        for paragraph in section.paragraphs:
            if length and length + len(paragraph) + 1 > budget:
                emit(buffer)
                buffer, length = [], 0
            if len(paragraph) > budget:
                if buffer:
                    emit(buffer)
                    buffer, length = [], 0
                for piece in _split_long(paragraph, budget, overlap):
                    emit([piece])
                continue
            buffer.append(paragraph)
            length += len(paragraph) + 1
        if buffer:
            emit(buffer)

    return passages
