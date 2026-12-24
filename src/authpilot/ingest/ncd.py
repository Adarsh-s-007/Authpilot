"""Parse a CMS National Coverage Determination, which the CMS API returns as HTML inside JSON."""

import html
import json
import re
from html.parser import HTMLParser
from pathlib import Path

from authpilot.ingest.sections import Block, Section

FIELDS = {
    "item_service_description": "Item/Service Description",
    "indications_limitations": "Indications and Limitations of Coverage",
}

# Sections without content still get a line, which search would otherwise return as a result.
_EMPTY = re.compile(r"N/A\.?|\(This NCD (?:was )?last reviewed .*\)", re.I)


def parse_ncd(path: Path) -> list[Section]:
    record = json.loads(path.read_text(encoding="utf-8"))["data"][0]
    sections = []
    for name, label in FIELDS.items():
        # The API double-escapes its HTML.
        reader = _Reader(label)
        reader.feed(html.unescape(html.unescape(record.get(name) or "")))
        reader.close()
        sections += [section for section in reader.sections if section.blocks]
    return sections


class _Reader(HTMLParser):
    """A paragraph whose whole text is bold is a heading. Lists keep their nesting depth."""

    def __init__(self, label: str):
        super().__init__(convert_charrefs=True)
        self.sections = [Section(path=[label], blocks=[])]
        self._depth = 0
        self._bold = 0
        self._in_item = False
        self._text = ""
        self._plain = ""  # the part of the text that is not bold

    def handle_starttag(self, tag, attrs):
        if tag == "strong":
            # Some headings close the paragraph before the bold tag, so bold can span paragraphs.
            self._bold += 1
        elif tag in ("p", "li", "ul", "ol", "br", "div"):
            self._flush()
            self._depth += tag in ("ul", "ol")
            self._in_item = self._in_item or tag == "li"

    def handle_endtag(self, tag):
        if tag == "strong":
            self._bold = max(0, self._bold - 1)
        elif tag in ("p", "li", "ul", "ol", "div"):
            self._flush()
            self._depth -= tag in ("ul", "ol")
            if tag == "li":
                self._in_item = False

    def handle_data(self, data):
        self._text += data
        if not self._bold:
            self._plain += data

    def close(self):
        super().close()
        self._flush()

    def _flush(self):
        text = " ".join(self._text.split())
        is_heading = text and not self._plain.strip() and not self._depth
        self._text = self._plain = ""
        if not text or _EMPTY.fullmatch(text):
            return
        if is_heading:
            root, *above = self.sections[-1].path
            # "2. Conditions" belongs under "B. Stimulators".
            nested = re.match(r"\d+\.", text) and above and re.match(r"[A-Z]\.", above[0])
            path = [root, above[0], text] if nested else [root, text]
            self.sections.append(Section(path=path, blocks=[]))
            return
        level = max(0, self._depth - 1)
        kind = "list_item" if self._depth else "text"
        self.sections[-1].blocks.append(Block(text=text, kind=kind, level=level))
