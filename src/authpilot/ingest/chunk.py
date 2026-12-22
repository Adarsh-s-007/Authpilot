"""Baseline chunker: overlapping fixed-size windows that never cross a page.

Section-aware chunking replaces this in the retrieval-quality phase. Golden labels point at
documents, pages and phrases rather than chunk IDs, so they survive that change.
"""

import hashlib
import re

from authpilot.schemas import Chunk, Page, PolicyVersion

# Sized for the 512-token limit of the baseline embedding model. Dense code tables use about
# three tokens per five-digit code.
CHUNK_CHARS = 1000
OVERLAP_CHARS = 150

CODE_PATTERN = re.compile(r"\b(?:\d{5}|\d{4}[TU]|[A-Z]\d{4})\b")


def chunk_pages(
    policy: PolicyVersion,
    pages: list[Page],
    size: int = CHUNK_CHARS,
    overlap: int = OVERLAP_CHARS,
) -> list[Chunk]:
    chunks = []
    for page_index, page in enumerate(pages):
        for window_index, text in enumerate(_windows(page.text, size, overlap)):
            chunks.append(
                Chunk(
                    chunk_id=(
                        f"{policy.doc_id}@{policy.version}"
                        f"#{page.number or f's{page_index + 1}'}.{window_index}"
                    ),
                    policy=policy,
                    locator=page.locator,
                    page=page.number,
                    text=text,
                    codes=sorted(set(CODE_PATTERN.findall(text))),
                    content_hash=hashlib.sha256(text.encode()).hexdigest(),
                )
            )
    return chunks


def _windows(text: str, size: int, overlap: int) -> list[str]:
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    windows = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # Prefer to break on whitespace so that codes and words stay whole.
            space = max(text.rfind(" ", start, end), text.rfind("\n", start, end))
            if space > start + overlap:
                end = space
        window = text[start:end].strip()
        if window:
            windows.append(window)
        if end == len(text):
            break
        start = end - overlap
        while start < end and not text[start].isspace():
            start += 1
    return windows
