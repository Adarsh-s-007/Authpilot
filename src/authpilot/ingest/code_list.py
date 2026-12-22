"""Parse UHC's prior-authorization list into one section per rule.

The list is a three-column table: procedures, rule, codes. One row can hold several rules, such as
"for all members" and "for members age 18 and older", and only the vertical position on the page
says which codes each rule covers. General PDF parsers lose that link, so this reads the ruled
lines and the position of every word.
"""

import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from statistics import median

from authpilot.ingest.sections import Block, Section

FOOTER_TOP = 740  # points from the top of the page
SAME_LINE = 5  # words whose baselines differ by less are on one line
PARAGRAPH_GAP = 17  # lines are 12 to 15 points apart inside a paragraph
LINE_HYPHEN = "\ufffe"  # how PDFium marks a hyphen at the end of a line
LEGAL_NOTICE = "Insurance coverage provided"  # follows the last row without a border
RULE_TOLERANCE = 9  # a rule and the first codes it covers start within this distance

PROCEDURE_CODE = r"(?:\d{5}|\d{4}[A-Z]|[A-Z]\d{4})"
DIAGNOSIS_CODE = r"[A-Z]\d[0-9A-Z](?:\.[0-9A-Z]{1,4})?"
_CODES = re.compile(rf"{PROCEDURE_CODE}(?: ?\*+)?(?: {PROCEDURE_CODE}(?: ?\*+)?)*")
_DIAGNOSES = re.compile(rf"{DIAGNOSIS_CODE}(?: {DIAGNOSIS_CODE})*")
# The rules that say which members they cover. Other text in the column applies to the whole row.
_MEMBER_RULE = re.compile(
    r"(?:authorization|notification) (?:is )?required for (?:all )?members", re.I
)
_MARKER = re.compile(r"\*|\d ?[A-Z]")  # the "*" or "2" that starts a footnote
_EXCEPTION = re.compile(r"not required (?:for|when)", re.I)


@dataclass(frozen=True)
class Word:
    text: str
    left: float
    baseline: float  # points from the top of the page


@dataclass(frozen=True)
class Line:
    page: int
    baseline: float
    text: str


@dataclass
class Row:
    procedures: list[Line] = field(default_factory=list)
    rules: list[Line] = field(default_factory=list)
    codes: list[Line] = field(default_factory=list)


def parse_code_list(path: Path) -> list[Section]:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(path)
    try:
        intro: list[Line] = []
        rows: list[Row] = []
        printed: set[str] = set()
        for number, page in enumerate(pdf, start=1):
            _read_page(page, number, intro, rows)
            width, height = page.get_size()
            body = page.get_textpage().get_text_bounded(0, height - FOOTER_TOP, width, height)
            printed |= set(find_codes(body))
    finally:
        pdf.close()
    if not rows:
        raise ValueError(f"{path.name} has no ruled table")
    sections = [Section(path=["General information"], blocks=_paragraphs(intro))]
    for index, row in enumerate(rows, start=1):
        sections += _row_sections(row, group=f"row-{index}")
    if missing := printed - set(find_codes(" ".join(_all_text(sections)))):
        raise ValueError(f"{path.name}: codes lost while parsing: {sorted(missing)}")
    return sections


def find_codes(text: str) -> list[str]:
    return re.findall(rf"\b{PROCEDURE_CODE}\b", text)


def _all_text(sections: list[Section]) -> Iterator[str]:
    for section in sections:
        yield from (block.text for block in [*section.context, *section.blocks])


def _read_page(page, number: int, intro: list[Line], rows: list[Row]) -> None:
    height = page.get_height()
    edges, columns = _ruled_lines(page, height)
    lines_between = _line_reader(page, number, height)
    if not edges:
        intro += lines_between(0, FOOTER_TOP, 0, page.get_width())
        return
    if not rows:
        intro += lines_between(0, edges[0], 0, page.get_width())
    notice = [
        line.baseline - PARAGRAPH_GAP / 2
        for line in lines_between(edges[-1], FOOTER_TOP, 0, page.get_width())
        if line.text.startswith(LEGAL_NOTICE)
    ]
    first = True
    for top, bottom in pairwise([*edges, *(notice or [FOOTER_TOP])]):
        cells = [lines_between(top, bottom, left, right) for left, right in pairwise(columns)]
        if not any(cells) or _text(cells[1]) == "Additional Information":
            continue
        row = Row(*cells)
        if first and rows and _continues(row):
            if "(cont" not in _text(row.procedures):
                rows[-1].procedures += row.procedures
            rows[-1].rules += row.rules
            rows[-1].codes += row.codes
        else:
            rows.append(row)
        first = False


def _ruled_lines(page, height: float) -> tuple[list[float], list[float]]:
    """Vertical positions of the row borders, and the horizontal column borders.

    A border is one segment per column at the same height. Underlined links are single segments.
    """
    import pypdfium2.raw as raw

    segments = []
    for item in page.get_objects(max_depth=4):
        if item.type == raw.FPDF_PAGEOBJ_PATH:
            left, bottom, right, top = item.get_bounds()
            if right - left > 100 and top - bottom < 2.5:
                segments.append((height - top, left, right))
    edges: list[float] = []
    columns: list[float] = []
    for top, _, _ in sorted(segments):
        beside = sorted({(round(s[1]), round(s[2])) for s in segments if abs(s[0] - top) < 1})
        if len(beside) != 3:
            continue
        columns = [beside[0][0], beside[1][0], beside[2][0], beside[2][1]]
        # Borders are drawn again where two rows meet.
        if not edges or top - edges[-1] > 4:
            edges.append(top)
    return edges, columns


def _line_reader(page, number: int, height: float):
    words = list(_words(page.get_textpage(), height))

    def lines_between(top: float, bottom: float, left: float, right: float) -> list[Line]:
        inside = [w for w in words if top <= w.baseline < bottom and left <= w.left < right]
        lines: list[list[Word]] = []
        for word in sorted(inside, key=lambda w: w.baseline):
            if lines and word.baseline - lines[-1][0].baseline < SAME_LINE:
                lines[-1].append(word)
            else:
                lines.append([word])
        return [
            Line(
                number,
                line[0].baseline,
                " ".join(word.text for word in sorted(line, key=lambda w: w.left)),
            )
            for line in lines
        ]

    return lines_between


def _words(text_page, height: float) -> Iterator[Word]:
    letters: list[tuple[str, float, float]] = []
    for index in range(text_page.count_chars() + 1):
        character = text_page.get_text_range(index, 1) if index < text_page.count_chars() else " "
        if character.strip():
            left, bottom, _, _ = text_page.get_charbox(index)
            letters.append((character, left, height - bottom))
        # A word hyphenated across two lines comes as one run, so split it at the break.
        if letters and (not character.strip() or character == LINE_HYPHEN):
            text = "".join(letter[0] for letter in letters)
            # The median ignores hyphens above the baseline and tails below it.
            yield Word(text, letters[0][1], median(letter[2] for letter in letters))
            letters = []


def _continues(row: Row) -> bool:
    """Whether the first row of a page belongs to the last row of the page before."""
    name = _text(row.procedures)
    return not name or not row.rules or "(cont" in name or name[0].islower()


def _row_sections(row: Row, group: str) -> list[Section]:
    """One section per member rule, each with the codes printed level with it or below it."""
    paragraphs = _paragraphs(row.rules)
    rules = [block for block in paragraphs if _MEMBER_RULE.search(block.text)]
    shared = [block for block in paragraphs if block not in rules]
    name = re.sub(r" ?\(cont\.?\)", "", _text(row.procedures)).strip()

    sections = []
    for index, rule in enumerate(rules or [None]):
        following = rules[index + 1] if index + 1 < len(rules) else None
        lines = [
            line
            for line in row.codes
            if (index == 0 or _reaches(line, rule))
            and (following is None or not _reaches(line, following))
        ]
        sections.append(
            Section(
                path=[name],
                context=[*([rule] if rule else []), *shared],
                blocks=_code_blocks(lines) or [Block(text="", page=row.procedures[0].page)],
                group=group,
            )
        )
    return sections


def _reaches(line: Line, rule: Block) -> bool:
    return line.page > rule.page or (
        line.page == rule.page and line.baseline >= rule.top - RULE_TOLERANCE
    )


def _code_blocks(lines: list[Line]) -> list[Block]:
    """Runs of codes, runs of diagnosis codes, and the text between them."""
    blocks: list[Block] = []
    previous: Line | None = None
    for line in lines:
        last = blocks[-1] if blocks else None
        if _CODES.fullmatch(line.text):
            kind = "codes"
        elif _DIAGNOSES.fullmatch(line.text):
            kind = "diagnoses"
        elif last and last.kind in ("text", "note") and _follows(line, previous):
            if not _MARKER.match(line.text):
                last.text = _append(last.text, line.text)
                previous = line
                continue
            kind = "note"
        else:
            kind = "note" if _MARKER.match(line.text) or _EXCEPTION.search(line.text) else "text"
        if last and last.kind == kind and last.page == line.page and kind in ("codes", "diagnoses"):
            last.text += f"\n{line.text}"
        else:
            blocks.append(Block(text=line.text, page=line.page, top=line.baseline, kind=kind))
        previous = line
    return blocks


def _follows(line: Line, previous: Line | None) -> bool:
    """Whether a line continues the paragraph of the line above it."""
    return (
        previous is not None
        and previous.page == line.page
        and line.baseline - previous.baseline < PARAGRAPH_GAP
    )


def _paragraphs(lines: list[Line]) -> list[Block]:
    blocks: list[Block] = []
    previous: Line | None = None
    for line in lines:
        if _follows(line, previous):
            blocks[-1].text = _append(blocks[-1].text, line.text)
        else:
            blocks.append(Block(text=line.text, page=line.page, top=line.baseline))
        previous = line
    return blocks


def _append(text: str, line: str) -> str:
    return text[:-1] + "-" + line if text.endswith(LINE_HYPHEN) else f"{text} {line}"


def _text(lines: list[Line]) -> str:
    return " ".join(block.text for block in _paragraphs(lines))
