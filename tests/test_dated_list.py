"""A list with one row per code and its own dates, tested on small PDFs drawn here."""

from itertools import pairwise

import pytest
from conftest import make_policy
from test_code_list import write_pdf

from authpilot.ingest.chunk import chunk_sections
from authpilot.ingest.dated_list import COLUMNS, parse_dated_list

EDGES = (20, 70, 140, 190, 240, 290, 350, 470, 550)
ROW = 50
LEGEND = [
    (20, 60, "January 2027"),
    (20, 80, "Basic Standard - A lower touch care management model."),
    (20, 100, "* Code may be delegated to EviCore for certain clients."),
]


def table(*rows, border_above_header=True):
    """A page with the names of the columns above the rows, one word per line."""
    printed = [COLUMNS, *rows]
    tops = [50 + ROW * index for index in range(len(printed) + 1)]
    texts = [
        (left + 2, top + 10 + 9 * line, word)
        for top, row in zip(tops, printed, strict=False)
        for left, cell in zip(EDGES, row, strict=False)
        for line, word in enumerate(cell.split())
    ]
    across = tops if border_above_header else tops[1:]
    lines = [(left, right, top) for top in across for left, right in pairwise(EDGES)]
    lines += [(edge, edge + 0.5, tops[-1], tops[-1] - tops[0]) for edge in EDGES]
    return texts, lines


def row(code, starts="10/1/2006", ends="", aca="", comment="", full="X", basic=""):
    return (code, "Words of the AMA", starts, ends, aca, comment, full, basic)


@pytest.fixture
def chunks(tmp_path):
    def build(*pages):
        path = write_pdf(tmp_path / "list.pdf", [(LEGEND, []), *pages])
        return chunk_sections(make_policy(), parse_dated_list(path))

    return build


@pytest.mark.parametrize("border_above_header", [True, False])
def test_codes_with_the_same_dates_and_marks_share_a_row(chunks, border_above_header):
    page = table(
        row("72148*"),
        row("72149*"),
        row("99183", starts="1/1/2027", basic="X"),
        border_above_header=border_above_header,
    )
    _, scans, oxygen = chunks(page)
    assert (scans.codes, scans.locator) == (["72148", "72149"], "p. 2")
    assert "Complete/PHS+/Preferred: X\nBasic Standard: (blank)" in scans.text
    assert "delegated to EviCore" in scans.text
    assert oxygen.codes == ["99183"]
    assert "Precert Effective Date: 1/1/2027" in oxygen.text
    assert "delegated" not in oxygen.text


def test_each_page_is_cited_by_itself_and_descriptions_are_left_out(chunks):
    first, second = chunks(table(row("72148")), table(row("72149")))[1:]
    assert [first.locator, second.locator] == ["p. 2", "p. 3"]
    assert "AMA" not in first.text + second.text


def test_a_table_with_other_columns_is_refused(chunks):
    texts, lines = table(row("72148"))
    renamed = [(x, y, "Region" if text == "Comments" else text) for x, y, text in texts]
    with pytest.raises(ValueError, match="unexpected columns"):
        chunks((renamed, lines))
