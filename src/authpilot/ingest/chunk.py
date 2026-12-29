"""Turn parsed policies into chunks.

`chunk_sections` is what AuthPilot uses. `chunk_pages` is the Phase 1 baseline, overlapping windows
of plain text, kept so that the ablation table can be reproduced.
"""

import hashlib
import re

from authpilot.ingest.sections import Block, Section
from authpilot.schemas import Chunk, Page, PolicyVersion

# Sized for the 512-token limit of the baseline embedding model. Dense code tables use about
# three tokens per five-digit code.
CHUNK_CHARS = 1000
OVERLAP_CHARS = 150

# A section is split above this size, but only between criteria sets. The embedding model reads the
# first 512 tokens, about 2,000 characters of prose.
SECTION_CHARS = 1800
CRITERIA_SET_CHARS = 2600  # a set or table stays whole up to this size
CODE_RUN_CHARS = 600

# CPT and HCPCS codes, and the package codes of PM-JAY such as SB039A.
CODE_PATTERN = re.compile(r"\b(?:\d{5}|\d{4}[A-Z]|[A-Z]\d{4}|[A-Z]{2}\d{3}[A-Z])\b")
_CODE_RANGE = re.compile(r"\b([A-Z])(\d{4}) ?[-–] ?\1(\d{4})\b")
_DIAGNOSIS = r"[A-Z]\d[0-9A-Z](?:\.[0-9A-Z]{1,4})?"
DIAGNOSIS_PATTERN = re.compile(rf"\b{_DIAGNOSIS}\b")
_DIAGNOSIS_RANGE = re.compile(r"\b([A-Z]\d\d\.\d?)(\d) ?- ?\1(\d)\b")


def chunk_sections(policy: PolicyVersion, sections: list[Section]) -> list[Chunk]:
    """One chunk per section, or several that each repeat the section's lead-in."""
    chunks = []
    for index, section in enumerate(sections):
        pieces = _split_codes(section) if section.group else _split_prose(section)
        for part, piece in enumerate(pieces):
            heading = " > ".join(section.path)
            text = "\n".join([heading, *(_render(block) for block in piece if block.text)])
            # A row's rule and footnotes may mention codes that another row covers.
            listed = " ".join(b.text for b in piece[len(section.context) :] if b.kind != "note")
            pages = sorted({block.page for block in piece if block.page is not None})
            chunks.append(
                Chunk(
                    chunk_id=f"{policy.doc_id}@{policy.version}#s{index}.{part}",
                    policy=policy,
                    section=heading,
                    locator=_locator(pages) or heading,
                    pages=pages,
                    text=text,
                    codes=_codes(listed if section.group else text),
                    diagnoses=_diagnoses(text) if section.group else [],
                    code_table=section.code_table,
                    lookup_only=section.lookup_only,
                    specialty=section.specialty,
                    group=section.group and f"{policy.doc_id}@{policy.version}#{section.group}",
                    content_hash=_hash(policy.title, text),
                )
            )
    return chunks


def _render(block: Block) -> str:
    return f"{'  ' * block.level}- {block.text}" if block.kind == "list_item" else block.text


def _split_prose(section: Section) -> list[list[Block]]:
    """Pack whole criteria sets together until a chunk is full."""
    pieces: list[list[Block]] = []
    for criteria_set in _criteria_sets(section.blocks):
        whole = _size(criteria_set) <= CRITERIA_SET_CHARS
        for part in [criteria_set] if whole else _split_set(criteria_set):
            if pieces and _size(pieces[-1]) + _size(part) <= SECTION_CHARS:
                pieces[-1] += part
            else:
                pieces.append(part)
    return [[*section.context, *piece] for piece in pieces]


def _criteria_sets(blocks: list[Block]) -> list[list[Block]]:
    """A lead-in such as "when all of the following are met:" together with its whole list."""
    sets: list[list[Block]] = []
    for block in blocks:
        previous = sets[-1][-1] if sets else None
        continues = previous is not None and (
            block.kind == "list_item"
            or block.text.lower().strip(" .;") in ("and", "or", "and/or")
            or (previous.kind == "text" and previous.text.endswith(":"))
        )
        if continues:
            sets[-1].append(block)
        else:
            sets.append([block])
    return sets


def _split_set(blocks: list[Block]) -> list[list[Block]]:
    """Split a very long set between its top-level items. Each part repeats the lead-in."""
    first_item = next((i for i, b in enumerate(blocks) if b.kind == "list_item"), len(blocks))
    lead_in, rest = blocks[:first_item], blocks[first_item:]
    parts: list[list[Block]] = []
    for item in _top_level_items(rest):
        if parts and _size(parts[-1]) + _size(item) <= SECTION_CHARS:
            parts[-1] += item
        elif _size(lead_in) + _size(item) <= CRITERIA_SET_CHARS:
            parts.append([*lead_in, *item])
        else:
            parts += _split_item(lead_in, item)
    return parts or [blocks]


def _top_level_items(blocks: list[Block]) -> list[list[Block]]:
    """Each outermost list item with everything nested below it."""
    items: list[list[Block]] = []
    for block in blocks:
        if items and (block.kind != "list_item" or block.level > items[-1][0].level):
            items[-1].append(block)
        else:
            items.append([block])
    return items


def _split_item(lead_in: list[Block], item: list[Block]) -> list[list[Block]]:
    """Split one very long item. Each part repeats the lead-in and the open parent items."""
    parts: list[list[Block]] = [list(lead_in)]
    parents: list[Block] = []
    for block in item:
        parents = [b for b in parents if b.level < block.level]
        if _size(parts[-1]) + len(block.text) > SECTION_CHARS and parts[-1] != lead_in + parents:
            parts.append([*lead_in, *parents])
        parts[-1].append(block)
        if block.kind == "list_item":
            parents.append(block)
    return parts


def _split_codes(section: Section) -> list[list[Block]]:
    """Each piece carries the rule, its run of codes and every footnote of the row."""
    runs: list[list[Block]] = []  # codes with the text that introduces them
    intro: list[Block] = []
    for block in section.blocks:
        if block.kind not in ("codes", "diagnoses"):
            intro.append(block)
            continue
        for lines in _batches(block.text.split("\n"), CODE_RUN_CHARS):
            # A run that goes on after a page break keeps the text that introduced it.
            introduced = intro or (
                runs[-1][:-1] if runs and runs[-1][-1].kind == block.kind else []
            )
            part = block.model_copy(update={"text": "\n".join(lines)})
            runs.append([*introduced, part])
            intro = []
    if intro:
        if runs:
            runs[-1] += intro
        else:
            runs.append(intro)

    pieces: list[list[Block]] = []
    for run in runs:
        if pieces and _size(pieces[-1]) + _size(run) <= CODE_RUN_CHARS:
            pieces[-1] += [block for block in run if block not in pieces[-1]]
        else:
            pieces.append(list(run))

    notes = [block for block in section.blocks if block.kind == "note"]
    listed_on = _locator(sorted({b.page for b in section.blocks if b.kind == "diagnoses"}))
    complete = []
    for piece in pieces:
        extra = [note for note in notes if note not in piece]
        if listed_on and not any(block.kind == "diagnoses" for block in piece):
            extra.append(
                Block(text=f"[The diagnosis codes are listed on {listed_on}.]", kind="note")
            )
        complete.append([*section.context, *piece, *extra])
    return complete


def _size(blocks: list[Block]) -> int:
    return sum(len(block.text) for block in blocks)


def _batches(lines: list[str], size: int) -> list[list[str]]:
    batches: list[list[str]] = [[]]
    for line in lines:
        if batches[-1] and sum(map(len, batches[-1])) + len(line) > size:
            batches.append([])
        batches[-1].append(line)
    return batches


def _codes(text: str) -> list[str]:
    """Procedure codes, with ranges such as "J9000-J9999" written out."""
    found = set(CODE_PATTERN.findall(text))
    for letter, first, last in _CODE_RANGE.findall(text):
        found |= {f"{letter}{number:04d}" for number in range(int(first), int(last) + 1)}
    return sorted(found)


def _diagnoses(text: str) -> list[str]:
    """ICD-10 codes in a rule, with ranges such as "E66.1-E66.3" written out."""
    found = set(DIAGNOSIS_PATTERN.findall(text))
    for stem, first, last in _DIAGNOSIS_RANGE.findall(text):
        found |= {f"{stem}{digit}" for digit in range(int(first), int(last) + 1)}
    return sorted(found)


def _locator(pages: list[int]) -> str:
    """Pages as "p. 4", "pp. 4-6" or "pp. 4, 9"."""
    if not pages:
        return ""
    if len(pages) == 1:
        return f"p. {pages[0]}"
    if pages[-1] - pages[0] == len(pages) - 1:
        return f"pp. {pages[0]}-{pages[-1]}"
    return "pp. " + ", ".join(map(str, pages))


def _hash(*parts: str) -> str:
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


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
                    pages=[page.number] if page.number else [],
                    text=text,
                    codes=sorted(set(CODE_PATTERN.findall(text))),
                    content_hash=_hash(text),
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
