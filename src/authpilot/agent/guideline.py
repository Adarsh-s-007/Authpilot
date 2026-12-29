"""Turn a PM-JAY treatment guideline into criteria.

The guideline prints its documents and questions for each package code, so code picks the ones for
the request, in the guideline's own words. The model is asked only about one of them at a time.
"""

import re
from collections.abc import Iterable, Iterator
from dataclasses import replace

from authpilot.agent.statements import Asks, Statement, read_paragraphs
from authpilot.ingest.pmjay import DOCUMENTS, POINTERS, QUESTIONS
from authpilot.schemas import Chunk

_EXPECTS_NO = re.compile(r"[?–-] ?No\W*$")


def guideline_criteria(chunks: Iterable[Chunk], code: str) -> list[Statement]:
    """Documents first, because a missing one stops the request at once."""
    chunks = list(chunks)
    return [
        *_for_code(chunks, DOCUMENTS, code),
        *_for_code(chunks, QUESTIONS, code),
        *_pointers(chunks),
    ]


def _for_code(chunks: list[Chunk], title: str, code: str) -> Iterator[Statement]:
    for chunk in chunks:
        if not chunk.section.startswith(title) or code not in chunk.codes:
            continue
        for item in read_paragraphs([chunk]):
            if title == DOCUMENTS:
                yield replace(item, asks=Asks.DOCUMENT)
            elif _EXPECTS_NO.search(item.text):
                # "Cholecystectomy done in the past? No" is worth a line only if the answer is yes.
                yield replace(item, asks=Asks.NO, is_aside=True)
            else:
                yield replace(item, asks=Asks.YES)


def _pointers(chunks: list[Chunk]) -> Iterator[Statement]:
    """All pointers together. They describe typical patients, and nobody has every sign."""
    for chunk in chunks:
        if chunk.section.startswith(POINTERS):
            items = read_paragraphs([chunk])
            yield Statement(POINTERS, chunk, children=items, asks=Asks.POINTERS)
