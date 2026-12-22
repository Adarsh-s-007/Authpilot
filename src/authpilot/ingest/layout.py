"""Parse a policy PDF into sections with Docling, a layout model that finds headings and tables.

Docling needs PyTorch, so it is an optional install (`pip install -e ".[ingest]"`), and parse.py
saves the result. Serving and re-indexing do not need it.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from authpilot.ingest.sections import Block, Section

# Headings of parts that hold no criteria. Indexing them only adds near-duplicates: the evidence
# review and the references are most of a UHC policy.
_SKIPPED = re.compile(
    r"^(?:table of contents|guideline$|references|clinical evidence|description of services"
    r"|evidence discussion|benefit considerations|u\.s\. food and drug administration"
    r"|policy history|instructions for use|related|application$|unitedhealthcare"
    r"|medical records documentation)",
    re.I,
)
_CODE_TABLE = re.compile(r"^(?:applicable codes|procedure codes)", re.I)
_STAMP = re.compile(r"(?:SP(?:\.\w+)+|v\d+(?:\.\d+)+)")  # "SP.LB.0005.1.A" and "v3.0.2026"
_BULLET = re.compile(r"^[\u2022\u25e6\u25aa\u00b7\uf0b7\uf0a7\uf0dc\uf0d8o]\s+")
# Depth by bullet shape. Docling often reports one left edge for a whole nested list.
_DEPTH = {"o": 1, "\u25e6": 1, "\u25aa": 2, "\uf0a7": 2}
SAME_INDENT = 6  # points


@dataclass
class Item:
    """One element of a page, independent of Docling's own types."""

    label: str  # section_header, list_item, table, or anything else for plain text
    text: str
    page: int
    left: float = 0.0
    top: float = 0.0  # points above the bottom of the page
    size: float = 0.0  # font size, for headings
    bullet: str = ""


def parse_pdf(path: Path, pages: tuple[int, int] | None) -> list[Section]:
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions(do_ocr=False, do_table_structure=True)
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )
    result = converter.convert(path, **({"page_range": pages} if pages else {}))
    return build_sections(read_items(result.document, path))


def build_sections(items: Iterable[Item]) -> list[Section]:
    """Group items under their headings, in the order they are printed.

    These policies have one column, so top to bottom is the reading order. Docling's own order put
    the end of one criteria list into the next list when the page broke between them.
    """
    sections: list[Section] = []
    trail: list[tuple[float, str]] = []  # open headings with their font size
    open_items: list[tuple[float, int]] = []  # left edge and depth of the enclosing list items
    for item in sorted(items, key=lambda i: (i.page, -i.top, i.left)):
        if not item.text or _STAMP.fullmatch(item.text):
            continue
        # "All of the following are required:" is set like a heading but introduces a list.
        if item.label == "section_header" and not item.text.endswith(":"):
            trail = [entry for entry in trail if entry[0] > item.size]
            trail.append((item.size, item.text))
            names = [name for _, name in trail]
            is_table = any(_CODE_TABLE.match(name) for name in names)
            sections.append(Section(path=names, blocks=[], code_table=is_table))
            open_items = []
            continue
        if not sections:
            continue  # the title block above the first heading
        level = 0
        if item.label == "list_item":
            parents = [depth for left, depth in open_items if left < item.left - SAME_INDENT]
            level = _DEPTH.get(item.bullet, parents[-1] + 1 if parents else 0)
            open_items = [entry for entry in open_items if entry[1] < level]
            open_items.append((item.left, level))
        else:
            open_items = []
        kind = item.label if item.label in ("list_item", "table") else "text"
        sections[-1].blocks.append(Block(text=item.text, page=item.page, kind=kind, level=level))
    return [s for s in sections if s.blocks and not any(_SKIPPED.match(name) for name in s.path)]


def read_items(document, path: Path) -> list[Item]:
    """Convert a Docling document, leaving out pictures and running headers and footers."""
    from docling_core.types.doc import ContentLayer

    furniture = {
        clean(getattr(element, "text", ""))
        for element, _ in document.iterate_items(included_content_layers={ContentLayer.FURNITURE})
    } - {""}
    items = []
    headings = []
    for element, _ in document.iterate_items():
        label = element.label.value
        if not element.prov or label in ("picture", "document_index"):
            continue
        text = getattr(element, "text", "")
        if clean(text) in furniture:
            continue
        printed_bullet = _BULLET.match(text)
        box = element.prov[0].bbox
        item = Item(
            label=label,
            text=table_text([cell.text for cell in row] for row in element.data.grid)
            if label == "table"
            else clean(text),
            page=element.prov[0].page_no,
            left=box.l,
            top=box.t,
            bullet=getattr(element, "marker", "")
            or (printed_bullet.group().strip() if printed_bullet else ""),
        )
        items.append(item)
        if label == "section_header":
            headings.append((item, box))
    _set_font_sizes(path, headings)
    return items


def _set_font_sizes(path: Path, headings: list) -> None:
    """Docling reports no heading levels, but the font size gives them."""
    import pypdfium2 as pdfium
    import pypdfium2.raw as raw

    pdf = pdfium.PdfDocument(path)
    try:
        characters: dict[int, list[tuple[float, float, float]]] = {}
        for item, box in headings:
            if item.page not in characters:
                text_page = pdf[item.page - 1].get_textpage()
                characters[item.page] = [
                    (left, bottom, raw.FPDFText_GetFontSize(text_page.raw, index))
                    for index in range(text_page.count_chars())
                    for left, bottom, _, _ in [text_page.get_charbox(index)]
                ]
            inside = [
                size
                for left, bottom, size in characters[item.page]
                if box.l - 1 <= left <= box.r and box.b - 1 <= bottom <= box.t and size > 1
            ]
            item.size = round(max(inside, default=box.t - box.b))
    finally:
        pdf.close()


def clean(text: str) -> str:
    text = " ".join(text.split())
    text = re.sub(r" ([\u00ae\u2122])", r"\1", text)  # "CPT ® 72148"
    return _BULLET.sub("", text)


def table_text(rows: Iterable[list[str]]) -> str:
    """One line per row. Lists inside a cell keep one item per line."""
    lines = []
    for row in rows:
        # A cell that spans columns comes once per column.
        cells = list(dict.fromkeys(clean(cell) for cell in row))
        lines.append(" | ".join(cell for cell in cells if cell))
    text = "\n".join(line for line in lines if line)
    return re.sub(r"\s*([\u00b7\u2022\u25e6\u25aa]) ", r"\n\1 ", text).strip()
