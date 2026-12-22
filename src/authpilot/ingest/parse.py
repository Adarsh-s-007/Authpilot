"""Turn raw policy files into citable pages.

This is the baseline parser: plain text extraction with no layout model. It loses table and list
structure, which is the gap Docling is meant to close in the retrieval-quality phase.
"""

import html
import json
import re
from pathlib import Path

from pypdf import PdfReader

from authpilot.ingest.manifest import SourceDocument
from authpilot.schemas import Page

NCD_SECTIONS = {
    "item_service_description": "Item/Service Description",
    "indications_limitations": "Indications and Limitations of Coverage",
}


class UnexpectedContentError(ValueError):
    """The file is not the policy version the manifest describes."""


def parse_document(doc: SourceDocument, path: Path) -> list[Page]:
    pages = _parse_pdf(path, doc.pages) if doc.is_pdf else _parse_ncd(path)
    # Collapse whitespace so that an expected phrase still matches when it wraps across lines.
    text = " ".join(" ".join(page.text for page in pages).split())
    missing = [phrase for phrase in doc.expect if phrase not in text]
    if missing:
        raise UnexpectedContentError(
            f"{doc.key}: expected text not found: {missing}. The payer may have replaced the file "
            "at this URL. Add the new version to the manifest instead of reusing this one."
        )
    return pages


def _parse_pdf(path: Path, page_range: tuple[int, int] | None) -> list[Page]:
    reader = PdfReader(path)
    first, last = page_range or (1, len(reader.pages))
    pages = []
    for number in range(first, last + 1):
        text = _tidy(reader.pages[number - 1].extract_text())
        if text:
            pages.append(Page(locator=f"p. {number}", number=number, text=text))
    return pages


def _parse_ncd(path: Path) -> list[Page]:
    record = json.loads(path.read_text(encoding="utf-8"))["data"][0]
    header = f"NCD {record['document_display_id']} {record['title']}"
    pages = []
    for field, label in NCD_SECTIONS.items():
        text = _tidy(_strip_html(record.get(field) or ""))
        if text:
            pages.append(Page(locator=label, text=f"{header}\n{label}\n{text}"))
    return pages


def _strip_html(value: str) -> str:
    # The API double-escapes its HTML, so unescape twice before removing tags.
    value = html.unescape(html.unescape(value))
    value = re.sub(r"<(?:br|/p|/li|/tr|/h\d)[^>]*>", "\n", value)
    return re.sub(r"<[^>]+>", "", value)


def _tidy(text: str) -> str:
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\s*\n\s*", "\n", text).strip()
