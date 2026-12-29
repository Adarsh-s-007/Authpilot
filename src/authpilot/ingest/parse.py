"""Turn raw policy files into sections, or into plain pages for the Phase 1 baseline."""

import hashlib
import html
import json
import re
from pathlib import Path

from pypdf import PdfReader

from authpilot.ingest.manifest import SourceDocument
from authpilot.ingest.ncd import FIELDS, parse_ncd
from authpilot.ingest.sections import Section
from authpilot.schemas import DocKind, Page

# Raise this when a change to layout.py or code_list.py should replace the saved results.
PARSER_VERSION = 1


class UnexpectedContentError(ValueError):
    """The file is not the policy version the manifest describes."""


class ParserNotInstalledError(RuntimeError):
    pass


def load_sections(doc: SourceDocument, path: Path, parsed_dir: Path) -> list[Section]:
    """Sections of one policy. PDFs are parsed once and saved, because Docling is slow."""
    if not doc.is_pdf:
        parse_pages(doc, path)  # checks the content
        return parse_ncd(path)

    saved = read_saved(doc, path, parsed_dir)
    if saved is not None:
        return saved
    parse_pages(doc, path)
    sections = _parse_layout(doc, path)
    save_sections(doc, path, parsed_dir, sections)
    return sections


def read_saved(doc: SourceDocument, path: Path, parsed_dir: Path) -> list[Section] | None:
    """Saved sections, unless the file or the parser has changed since."""
    saved = parsed_dir / f"{doc.key}.json"
    if not saved.exists():
        return None
    stored = json.loads(saved.read_text(encoding="utf-8"))
    if (stored["sha256"], stored["parser_version"]) != (_digest(path), PARSER_VERSION):
        return None
    return [Section.model_validate(section) for section in stored["sections"]]


def save_sections(
    doc: SourceDocument, path: Path, parsed_dir: Path, sections: list[Section]
) -> None:
    saved = parsed_dir / f"{doc.key}.json"
    saved.parent.mkdir(parents=True, exist_ok=True)
    content = {
        "sha256": _digest(path),
        "parser_version": PARSER_VERSION,
        "sections": [section.model_dump(mode="json") for section in sections],
    }
    saved.write_text(json.dumps(content, ensure_ascii=False, indent=1), encoding="utf-8")


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _parse_layout(doc: SourceDocument, path: Path) -> list[Section]:
    try:
        if doc.policy.kind is DocKind.TREATMENT_GUIDELINE:
            from authpilot.ingest.pmjay import parse_guideline

            return parse_guideline(path)
        if doc.policy.kind is DocKind.PA_LIST:
            if doc.table == "packages":
                from authpilot.ingest.pmjay import parse_package_list

                return parse_package_list(path)
            if doc.table == "specialties":
                from authpilot.ingest.pmjay import parse_user_guidelines

                return parse_user_guidelines(path)
            if doc.table == "dates":
                from authpilot.ingest.dated_list import parse_dated_list

                return parse_dated_list(path)
            from authpilot.ingest.code_list import parse_code_list

            return parse_code_list(path)
        from authpilot.ingest.layout import parse_pdf

        return parse_pdf(path, doc.pages)
    except ModuleNotFoundError as error:
        raise ParserNotInstalledError(
            f"{doc.key} has not been parsed yet and {error.name} is not installed. "
            'Run `pip install -e ".[ingest]"`, then `authpilot parse`.'
        ) from error


def parse_pages(doc: SourceDocument, path: Path) -> list[Page]:
    """Plain text without a layout model, checked against the phrases the manifest expects."""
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
    for field, label in FIELDS.items():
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
