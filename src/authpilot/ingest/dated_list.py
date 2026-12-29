"""Parse a prior-authorization list that is a table with one code per row.

Cigna prints a start date, an end date and a mark per type of plan beside every code. The rows of a
page that say the same become one section, so a citation still names the page. The descriptions of
the codes are left out: they belong to the AMA, and a lookup by code does not need them.
"""

import re
from itertools import pairwise
from pathlib import Path

from authpilot.ingest.code_list import find_codes
from authpilot.ingest.sections import Block, Section

STARTS = "Precert Effective Date"
ENDS = "Precert Removal Date"
ACA_STARTS = "ACA/IFP Precert Effective Date"
COMMENTS = "Comments"
FULL_PLANS = "Complete/PHS+/Preferred"
BASIC_PLANS = "Basic Standard"
COLUMNS = ("Code", "Code Description", STARTS, ENDS, ACA_STARTS, COMMENTS, FULL_PLANS, BASIC_PLANS)
BLANK = "(blank)"

SAME_LINE = 4  # points between two drawings of one border
# PDFium marks a hyphen at the end of a line with U+FFFE. Two dates have a control character.
_UNSEEN = {0xFFFE: "-", **{number: " " for number in range(32)}}
_DELEGATED = re.compile(r"^\* ?Code may be delegated.*", re.M)


def parse_dated_list(path: Path) -> list[Section]:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(path)
    sections: list[Section] = []
    intro = ""
    try:
        for number, page in enumerate(pdf, start=1):
            table = _read_table(page)
            if table:
                sections += _page_sections(table, number, intro)
            elif not sections:
                text = page.get_textpage().get_text_range()
                intro += text.replace("\r", "")
            else:
                raise ValueError(f"{path.name}: page {number} has no table")
    finally:
        pdf.close()
    if not sections:
        raise ValueError(f"{path.name} has no table")
    general = Block(text=" ".join(intro.split()), page=1)
    about = Section(path=["General information"], blocks=[general], lookup_only=True)
    return [about, *sections]


def _read_table(page) -> list[tuple[str, ...]]:
    """The rows below the header, one text per column."""
    rows, columns = _borders(page)
    if len(columns) != len(COLUMNS) + 1 or len(rows) < 2:
        return []
    text_page, height = page.get_textpage(), page.get_height()

    def cells(top: float, bottom: float) -> tuple[str, ...]:
        return tuple(
            " ".join(
                text_page.get_text_bounded(
                    left + 1, height - bottom + 1, right - 1, height - top - 1
                )
                .translate(_UNSEEN)
                .split()
            )
            for left, right in pairwise(columns)
        )

    table = [cells(top, bottom) for top, bottom in pairwise(rows)]
    # One edition draws a border above the names of the columns and the other does not.
    if not _is_header(table[0]):
        table.insert(0, cells(0, rows[0]))
    header, *table = table
    if not _is_header(header):
        raise ValueError(f"unexpected columns: {header}")
    first_column = text_page.get_text_bounded(columns[0], 0, columns[1], height)
    if missing := set(find_codes(first_column)) - set(find_codes(" ".join(r[0] for r in table))):
        raise ValueError(f"codes lost while parsing: {sorted(missing)}")
    return table


def _is_header(cells: tuple[str, ...]) -> bool:
    return ["".join(cell.split()) for cell in cells] == ["".join(name.split()) for name in COLUMNS]


def _borders(page) -> tuple[list[float], list[float]]:
    """Heights of the row borders, from the top of the page, and positions of the column borders."""
    import pypdfium2.raw as raw

    across, down = set(), set()
    height = page.get_height()
    for item in page.get_objects(max_depth=4):
        if item.type == raw.FPDF_PAGEOBJ_PATH:
            left, bottom, right, top = item.get_bounds()
            if top - bottom < SAME_LINE < right - left:
                across.add(height - top)
            elif right - left < SAME_LINE < top - bottom:
                down.add(left)
    return _distinct(across), _distinct(down)


def _distinct(positions: set[float]) -> list[float]:
    kept: list[float] = []
    for position in sorted(positions):
        if not kept or position - kept[-1] > SAME_LINE:
            kept.append(position)
    return kept


def _page_sections(table: list[tuple[str, ...]], page: int, intro: str) -> list[Section]:
    alike: dict[tuple[str, ...], list[str]] = {}
    for code, _, *rule in table:
        alike.setdefault(tuple(rule), []).append(code)
    delegated = _DELEGATED.search(intro)
    sections = []
    for index, (rule, codes) in enumerate(alike.items(), start=1):
        printed = dict(zip(COLUMNS[2:], rule, strict=True))
        plans = {name: printed.pop(name) or BLANK for name in (FULL_PLANS, BASIC_PLANS)}
        lines = [f"{name}: {value}" for name, value in {**printed, **plans}.items() if value]
        blocks = [Block(text="\n".join(codes), page=page, kind="codes")]
        if delegated and any("*" in code for code in codes):
            blocks.append(Block(text=delegated[0].strip(), page=page, kind="note"))
        sections.append(
            Section(
                path=[f"{STARTS} {printed[STARTS]}"],
                context=[Block(text="\n".join(lines), page=page)],
                blocks=blocks,
                lookup_only=True,
                group=f"page-{page}-{index}",
            )
        )
    return sections
