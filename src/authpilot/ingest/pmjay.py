"""Parse what India publishes about PM-JAY, its public health insurance (Ayushman Bharat).

Three kinds of documents belong together. The list of benefit packages prints the procedure codes,
the user guidelines say for each specialty whether pre-authorization is needed, and one guideline
per treatment says which documents and findings a request needs.

All of them have a plain text layer and a fixed wording, so no layout model is needed. A guideline
that is printed in another way raises an error instead of losing a line.
"""

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from authpilot.ingest.sections import Block, Section

POINTERS = "Clinical key pointers"
DOCUMENTS = "Mandatory documents at the time of pre-authorization"
QUESTIONS = "Questions with the expected answer"

# The first two letters of a package code, and the name of that specialty in the user guidelines.
# "IN" is missing on purpose: the guidelines have a rule for neuroradiology only, and the list of
# 2022 prints all of interventional radiology below these letters.
SPECIALTIES = {
    "BM": "Burns Management",
    "ER": "Emergency Room Packages",
    "ID": "Infectious Diseases",
    "MC": "Cardiology",
    "MG": "General Medicine",
    "MM": "Mental Disorders Package",
    "MN": "Neonatal Care Package",
    "MO": "Medical Oncology",
    "MP": "Pediatric Medical Management",
    "MR": "Radiation Oncology",
    "OT": "Organ and Tissue Transplant",
    "SB": "Orthopedics",
    "SC": "Surgical Oncology",
    "SE": "Ophthalmology",
    "SG": "General Surgery",
    "SL": "Otorhinolaryngology (ENT)",
    "SM": "Oral & Maxillofacial Surgery",
    "SN": "Neurosurgery",
    "SO": "Obstetrics & Gynecology",
    "SP": "Plastic & Reconstructive Surgery",
    "SS": "Pediatric Surgery",
    "ST": "Polytrauma",
    "SU": "Urology",
    "SV": "Cardio-thoracic & Vascular Surgery",
}

PACKAGE_CODE = re.compile(r"\b[A-Z]{2}\d{3}[A-Z]\b")
# PDFium marks a hyphen at the end of a line with U+FFFE and leaves out the line break.
_UNSEEN = {0xFFFE: "-", 0x0D: None}
_PAGE_FRAME = re.compile(r"National Health Authority Version [\d.]+ Dated .*|Page \d+ of \d+")
_HEADING = re.compile(r"3\.\d+ (\D.+)")
_NEXT_CHAPTER = re.compile(r"Section 4\b")
_MARKER = re.compile(r"(?:([a-z]|[ivxIVX]+)\.|(•)) ?")
_MARKS = re.compile(r"^(.*?) ?((?:\b(?:Yes|No|NA)\b ?)+)$")
_ANSWER = re.compile(r"[?–-] ?(Yes|No)\b[^?]*$")
# These are asked after the operation, when the hospital claims its money.
_AFTER_SURGERY = re.compile(r"\bpost-? ?op", re.I)
_FOR_A_REVISION = re.compile(r"undergoing Revision\b")


@dataclass
class _Line:
    page: int
    text: str


@dataclass
class _Item:
    page: int
    text: str
    level: int = 0
    marks: list[str] = field(default_factory=list)


def parse_package_list(path: Path) -> list[Section]:
    """The codes of each page, by specialty. The prices are left out."""
    codes: dict[tuple[int, str], dict[str, None]] = {}
    for line in _read(path):
        for code in PACKAGE_CODE.findall(line.text):
            codes.setdefault((line.page, code[:2]), {})[code] = None
    if not codes:
        raise ValueError(f"{path.name} has no package codes")
    return [
        Section(
            path=[SPECIALTIES.get(letters, letters)],
            blocks=[Block(text="\n".join(found), page=page, kind="codes")],
            lookup_only=True,
            group=f"page-{page}-{letters}",
            specialty=letters,
        )
        for (page, letters), found in codes.items()
    ]


def parse_user_guidelines(path: Path) -> list[Section]:
    """What the user guidelines say about each specialty. Not every one has a rule."""
    letters_of = {name: letters for letters, name in SPECIALTIES.items()}
    sections: list[Section] = []
    current: list[Block] | None = None
    for line in _read(path):
        if heading := _HEADING.fullmatch(line.text):
            name, current = _specialty(heading[1]), None
            if name in letters_of:
                letters = letters_of.pop(name)
                section = Section(path=[line.text], blocks=[], lookup_only=True, specialty=letters)
                sections.append(section)
                current = section.blocks
        elif _NEXT_CHAPTER.match(line.text):
            current = None
        elif current is not None:
            _continue_bullets(current, line)
    if letters_of:
        raise ValueError(f"{path.name}: no section was found for {sorted(letters_of)}")
    return [section for section in sections if section.blocks]


def parse_guideline(path: Path) -> list[Section]:
    """The parts of a treatment guideline that a request is checked against."""
    lines = list(_read(path))
    names = _procedures(_between(lines, r"Procedures covered", r"ALOS:"))
    if not names:
        raise ValueError(f"{path.name} names no package codes")
    codes = list(names)
    table = [Block(text="\n".join(f"{c} {n}" for c, n in names.items()), page=1, kind="codes")]
    sections = [
        Section(path=["Procedures covered"], blocks=table, code_table=True, lookup_only=True)
    ]
    pointers = _pointers(_between(lines, r"1\.2 Clinical key pointers", r"1\.3 ?\w"))
    sections.append(Section(path=[POINTERS], blocks=pointers, lookup_only=True))
    documents = _documents(
        _between(
            lines,
            r"i\. At the time of Pre-? ?authori[sz]ation",
            r"ii\. At the time of claim",
        )
    )
    questions = _questions(_between(lines, r"3\.2 Below mentioned", r"Till the time"))
    if not documents or not pointers:
        raise ValueError(f"{path.name}: the documents or the key pointers were not found")
    sections += _by_code(DOCUMENTS, codes, documents, path)
    asked = [
        _Item(
            item.page,
            item.text,
            marks=["Yes" if "Revision" in names[code] else "No" for code in codes]
            if _FOR_A_REVISION.search(item.text)
            else item.marks,
        )
        for item in questions
        if not _AFTER_SURGERY.search(item.text)
    ]
    return sections + _by_code(QUESTIONS, codes, asked, path)


def _read(path: Path) -> Iterator[_Line]:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(path)
    try:
        for number, page in enumerate(pdf, start=1):
            text = page.get_textpage().get_text_range().translate(_UNSEEN)
            for line in text.split("\n"):
                line = " ".join(line.split())
                if line and not _PAGE_FRAME.fullmatch(line):
                    yield _Line(number, line)
    finally:
        pdf.close()


def _between(lines: list[_Line], start: str, end: str) -> list[_Line]:
    """The lines from the one that matches `start` up to the one that matches `end`."""
    first = next((i for i, line in enumerate(lines) if re.match(start, line.text, re.I)), None)
    if first is None:
        return []
    last = next(
        (i for i, line in enumerate(lines[first:], first) if re.match(end, line.text, re.I)), None
    )
    return lines[first:last] if last else []


def _specialty(heading: str) -> str | None:
    return next((name for name in SPECIALTIES.values() if heading.startswith(name)), None)


def _continue_bullets(blocks: list[Block], line: _Line) -> None:
    text = line.text.removeprefix("•").strip()
    if blocks and not line.text.startswith("•") and not text.startswith("Pre-authorization"):
        blocks[-1].text = _join(blocks[-1].text, text)
    else:
        blocks.append(Block(text=text, page=line.page, kind="list_item"))


def _procedures(lines: list[_Line]) -> dict[str, str]:
    """The name of each package code. The name stands in front of the code, over several lines."""
    text = " ".join(line.text for line in lines)
    text = re.split(r"Package price(?: ?\(INR\))?\*?|Procedure price", text, maxsplit=1)[-1]
    names, start = {}, 0
    for match in PACKAGE_CODE.finditer(text):
        # What is left of the row before: its price and remarks. What is left of this one: its code
        # in the older edition.
        name = re.sub(r"^[\s\d,]*(?:\([^)]*\))?", "", text[start : match.start()])
        name = re.sub(r"\bS\d{6}\b|\bNew ?package\b|^\W*(?:[ivx]+\. )?", "", name, flags=re.I)
        names[match[0]] = " ".join(name.split()).removeprefix("*Implant price extra. ")
        start = match.end()
    return names


def _pointers(lines: list[_Line]) -> list[Block]:
    """Lettered items, with their bullets one level below."""
    blocks: list[Block] = []
    lettered = False
    for line in lines[1:]:
        marker = _MARKER.match(line.text)
        text = line.text[marker.end() :].strip() if marker else line.text
        if marker:
            lettered = lettered or bool(marker[1])
            level = 1 if marker[2] and lettered else 0
            blocks.append(Block(text=text, page=line.page, kind="list_item", level=level))
        elif blocks:
            blocks[-1].text = _join(blocks[-1].text, text)
        else:
            blocks.append(Block(text=text, page=line.page))
    return blocks


def _documents(lines: list[_Line]) -> list[_Item]:
    """The rows of the table. A row ends with one "Yes", "No" or "NA" for each column."""
    items: list[_Item] = []
    text, page = "", 0
    for line in lines[1:]:
        marked = _MARKS.match(line.text)
        text = _join(text, marked[1] if marked else line.text).strip()
        page = page or line.page
        if marked:
            items.append(_Item(page, re.sub(r"^[a-z]\. ", "", text), marks=marked[2].split()))
            text, page = "", 0
    return items


def _questions(lines: list[_Line]) -> list[_Item]:
    """Numbered questions. A line between two of them names the procedure that the next are for."""
    first = next((i for i, line in enumerate(lines) if line.text.endswith(":")), 0)
    items: list[_Item] = []
    headings: list[str] = []
    under: list[int] = []
    for line in lines[first + 1 :]:
        is_open = bool(items) and not _ANSWER.search(items[-1].text)
        if marker := _MARKER.match(line.text):
            items.append(_Item(line.page, line.text[marker.end() :].strip()))
            under.append(len(headings))
        elif is_open:
            items[-1].text = _join(items[-1].text, line.text)
        elif headings and len(headings) > (under[-1] if under else 0):
            headings[-1] = _join(headings[-1], line.text)
        else:
            headings.append(line.text)
    if len(headings) > 1:  # each procedure has questions of its own
        for item, number in zip(items, under, strict=True):
            item.marks = ["Yes" if number == n else "No" for n in range(1, len(headings) + 1)]
    return items


def _by_code(title: str, codes: list[str], items: list[_Item], path: Path) -> list[Section]:
    """One section for the codes that need the same items."""
    needed: dict[tuple[int, ...], list[str]] = {}
    for column, code in enumerate(codes):
        rows = []
        for row, item in enumerate(items):
            if len(item.marks) not in (0, 1, len(codes)):
                raise ValueError(f"{path.name}: {len(item.marks)} marks for {len(codes)} codes")
            mark = item.marks[column] if len(item.marks) > 1 else "".join(item.marks) or "Yes"
            if mark == "Yes":
                rows.append(row)
        needed.setdefault(tuple(rows), []).append(code)
    return [
        Section(
            path=[title, ", ".join(same)],
            blocks=[
                Block(text=items[row].text, page=items[row].page, kind="list_item") for row in rows
            ],
            lookup_only=True,
        )
        for rows, same in needed.items()
        if rows
    ]


def _join(text: str, more: str) -> str:
    return more if not text else f"{text}{more}" if text.endswith("-") else f"{text} {more}"
