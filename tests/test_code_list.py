"""The prior-auth list parser, tested on small PDFs drawn here."""

from itertools import pairwise

import pytest
from conftest import make_policy

from authpilot.ingest.chunk import chunk_sections
from authpilot.ingest.code_list import parse_code_list

COLUMNS = (7, 125, 273, 606)
HEADER = [(13, 42, "Procedures"), (131, 48, "Additional Information"), (280, 42, "Codes")]


def border(top):
    return [(left, right, top) for left, right in pairwise(COLUMNS)]


def write_pdf(path, pages):
    """Each page is (texts, lines): (x, y, text) and (left, right, y), measured from the top.

    A line can have a height as a fourth value, which draws a border between columns.
    """
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", b""]
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    kids = []
    for texts, lines in pages:
        drawing = [f"BT /F1 9 Tf {x} {792 - y} Td ({text}) Tj ET" for x, y, text in texts]
        drawing += [
            f"{left} {792 - y} {right - left} {(*height, 0.5)[0]} re f"
            for left, right, y, *height in lines
        ]
        stream = "\n".join(drawing).encode()
        objects.append(b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream))
        kids.append(len(objects) + 1)
        objects.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents %d 0 R "
            b"/Resources << /Font << /F1 3 0 R >> >> >>" % len(objects)
        )
    objects[1] = b"<< /Type /Pages /Count %d /Kids [%s] >>" % (
        len(kids),
        b" ".join(b"%d 0 R" % kid for kid in kids),
    )
    content, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(content))
        content += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    table = b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    content += b"xref\n0 %d\n0000000000 65535 f \n%s" % (len(objects) + 1, table)
    content += b"trailer << /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % (
        len(objects) + 1,
        content.index(b"xref\n"),
    )
    path.write_bytes(content)
    return path


@pytest.fixture
def chunks(tmp_path):
    def build(*pages):
        return chunk_sections(make_policy(), parse_code_list(write_pdf(tmp_path / "l.pdf", pages)))

    return build


def test_each_code_gets_the_rule_printed_beside_it(chunks):
    texts = [
        *HEADER,
        (13, 80, "Knee surgery"),
        (131, 80, "Prior authorization required"),
        (131, 92, "for all members"),
        (131, 150, "Prior authorization required"),
        (131, 162, "for members age 18 and older"),
        (280, 80, "11111"),
        (330, 80, "11112"),
        (280, 146, "22222"),
        (13, 220, "Hip surgery"),
        (131, 220, "Prior authorization required for all members"),
        (280, 220, "33333"),
        (20, 760, "Form 99999"),
    ]
    # The single line is an underlined link, not a border.
    lines = [*border(36), *border(66), *border(210), *border(300), (280, 430, 170)]
    found = {c.section + " " + c.text.split("\n")[1]: c.codes for c in chunks((texts, lines))}
    assert found == {
        "Knee surgery Prior authorization required for all members": ["11111", "11112"],
        "Knee surgery Prior authorization required for members age 18 and older": ["22222"],
        "Hip surgery Prior authorization required for all members": ["33333"],
    }


def test_a_row_continues_over_a_page_break_with_its_rule_and_footnote(chunks):
    first = [
        *HEADER,
        (13, 80, "Breast surgery"),
        (131, 80, "Prior authorization required for all members"),
        (280, 80, "19328"),
        (280, 120, "Not required for the following diagnosis codes:"),
        (280, 140, "C50.011 C50.012"),
    ]
    second = [
        *HEADER,
        (13, 80, "Breast surgery"),
        (13, 92, "\\(cont.\\)"),
        (280, 80, "C50.911"),
    ]
    borders = [*border(36), *border(66)]
    [chunk] = chunks((first, borders), (second, borders))
    assert chunk.codes == ["19328"]
    assert chunk.diagnoses == ["C50.011", "C50.012", "C50.911"]
    assert (chunk.pages, chunk.locator) == ([1, 2], "pp. 1-2")
    assert chunk.section == "Breast surgery"


def test_ranges_are_written_out_and_mentions_in_a_rule_do_not_count(chunks):
    texts = [
        *HEADER,
        (13, 80, "Chemotherapy"),
        (131, 80, "Prior authorization required for all members"),
        (131, 120, "J1442 is covered in another section"),
        (280, 80, "Drugs J9000-J9003, leucovorin J0640"),
    ]
    [chunk] = chunks((texts, [*border(36), *border(66)]))
    assert chunk.codes == ["J0640", "J9000", "J9001", "J9002", "J9003"]


def test_losing_a_code_is_an_error(tmp_path):
    outside = (1, 80, "44444")  # left of the first column
    texts = [*HEADER, (13, 80, "Surgery"), (280, 80, "11111"), outside]
    path = write_pdf(tmp_path / "list.pdf", [(texts, [*border(36), *border(66)])])
    with pytest.raises(ValueError, match=r"codes lost while parsing: \['44444'\]"):
        parse_code_list(path)
