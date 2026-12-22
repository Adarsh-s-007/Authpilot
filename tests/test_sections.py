"""Section building and chunking."""

import json

from conftest import make_policy

from authpilot.ingest.chunk import SECTION_CHARS, chunk_sections
from authpilot.ingest.layout import Item, build_sections, table_text
from authpilot.ingest.ncd import parse_ncd
from authpilot.ingest.sections import Block, Section


def heading(text, size, page=1, top=700.0):
    return Item("section_header", text, page, top=top, size=size)


def test_font_size_gives_the_heading_trail():
    sections = build_sections(
        [
            heading("Neck Pain (SP-3)", 40, top=700),
            heading("Neck Trauma (SP-3.2)", 24, top=650),
            Item("text", "SP.NP.0003.2.A", 1, top=640),
            heading("All of the following are required:", 12, top=630),
            Item("list_item", "X-ray results", 1, left=70, top=600),
            heading("References (SP-3)", 24, top=500),
            Item("text", "Smith 2020", 1, top=480),
            heading("Applicable Codes", 40, page=2),
            Item("table", "72141", 2, top=600),
        ]
    )
    assert [(s.path, [b.text for b in s.blocks], s.code_table) for s in sections] == [
        (
            ["Neck Pain (SP-3)", "Neck Trauma (SP-3.2)"],
            ["All of the following are required:", "X-ray results"],
            False,
        ),
        (["Applicable Codes"], ["72141"], True),
    ]


def test_items_are_read_top_to_bottom_whatever_order_the_parser_gave():
    [section] = build_sections(
        [
            heading("Coverage", 12),
            Item("list_item", "adult, first", 1, top=80),
            Item("list_item", "adolescent", 2, top=300),
            Item("list_item", "adult, second", 2, top=700),
        ]
    )
    assert [b.text for b in section.blocks] == ["adult, first", "adult, second", "adolescent"]


def test_list_depth_comes_from_the_bullet_or_the_indent():
    [section] = build_sections(
        [
            heading("Coverage", 12),
            Item("list_item", "top", 1, left=54, top=600),
            Item("list_item", "round", 1, left=54, top=590, bullet="o"),
            Item("list_item", "indented", 1, left=72, top=580),
            Item("list_item", "top again", 1, left=54, top=570),
        ]
    )
    assert [b.level for b in section.blocks] == [0, 1, 2, 0]
    [chunk] = chunk_sections(make_policy(), [section])
    assert chunk.text == "Coverage\n- top\n  - round\n    - indented\n- top again"


def test_table_cells_keep_their_lists():
    grid = [["Findings", "Imaging"], ["One of: · Fever · IV drug use", "MRI"], ["Note", "Note"]]
    assert table_text(grid) == "Findings | Imaging\nOne of:\n· Fever\n· IV drug use | MRI\nNote"


def item(text, level=0):
    return Block(text=text, page=1, kind="list_item", level=level)


def test_a_criteria_set_is_never_cut_to_fill_a_chunk():
    filler = Block(text="x" * (SECTION_CHARS - 200), page=1)
    criteria = [Block(text="Covered when all are met:", page=1)]
    criteria += [item(f"criterion {n} " + "y" * 80) for n in range(5)]
    ending = [Block(text="and", page=2), item("last criterion")]
    section = Section(path=["Coverage"], blocks=[filler, *criteria, *ending])
    first, second = chunk_sections(make_policy(), [section])
    assert "Covered when" not in first.text
    assert "criterion 0" in second.text and "last criterion" in second.text
    assert second.pages == [1, 2]


def test_parts_of_a_very_long_set_repeat_the_lead_in_and_the_parent_item():
    long = [item(f"{n} " + "z" * 200, level=1) for n in range(20)]
    blocks = [Block(text="Covered when:", page=1), item("One of the following:"), *long]
    chunks = chunk_sections(make_policy(), [Section(path=["Coverage"], blocks=blocks)])
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.text.startswith("Coverage\nCovered when:\n- One of the following:\n  - ")


def test_ncd_headings_and_nested_lists(tmp_path):
    html = (
        "<p><strong>B. Covered</strong></p><p>Covered when:</p>"
        "<ul><li>Group I<ul><li>Low oxygen</li></ul></li></ul>"
        "<strong><p>1. Conditions</p></strong><p><strong>NOTE:</strong> Ask first.</p>"
    )
    record = {"item_service_description": "", "indications_limitations": html}
    path = tmp_path / "ncd.json"
    path.write_text(json.dumps({"data": [record]}), "utf-8")
    covered, conditions = parse_ncd(path)
    root = "Indications and Limitations of Coverage"
    assert covered.path == [root, "B. Covered"]
    assert [(b.text, b.level) for b in covered.blocks] == [
        ("Covered when:", 0),
        ("Group I", 0),
        ("Low oxygen", 1),
    ]
    assert conditions.path == [root, "B. Covered", "1. Conditions"]
    assert [b.text for b in conditions.blocks] == ["NOTE: Ask first."]
