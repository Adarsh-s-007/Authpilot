"""Parse, chunk and index the corpus. Text that is already in the index is not embedded again."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from authpilot.config import Chunking, Settings
from authpilot.ingest.chunk import chunk_pages, chunk_sections
from authpilot.ingest.manifest import Manifest, SourceDocument
from authpilot.ingest.parse import load_sections, parse_pages
from authpilot.retrieval.store import PolicyIndex
from authpilot.schemas import Chunk


@dataclass
class IndexReport:
    documents: int = 0
    chunks: int = 0
    embedded: int = 0
    reused: int = 0
    deleted: int = 0


def build_chunks(doc: SourceDocument, settings: Settings, chunking: Chunking) -> list[Chunk]:
    path = _raw_file(doc, settings.raw_dir)
    if chunking is Chunking.WINDOWS:
        return chunk_pages(doc.policy, parse_pages(doc, path))
    return chunk_sections(doc.policy, load_sections(doc, path, settings.parsed_dir))


def parse_corpus(
    manifest: Manifest, settings: Settings, log: Callable[[str], None] = print
) -> None:
    """Parse every policy that is new or changed, and save the sections."""
    for doc in _available(manifest, settings.raw_dir, log):
        sections = load_sections(doc, _raw_file(doc, settings.raw_dir), settings.parsed_dir)
        log(f"parsed {doc.key}: {len(sections)} sections")


def index_corpus(
    manifest: Manifest,
    settings: Settings,
    index: PolicyIndex,
    chunking: Chunking = Chunking.SECTIONS,
    log: Callable[[str], None] = print,
) -> IndexReport:
    report = IndexReport()
    live_ids: set[str] = set()
    for doc in _available(manifest, settings.raw_dir, log):
        chunks = build_chunks(doc, settings, chunking)
        stored = index.upsert(chunks)
        live_ids.update(chunk.chunk_id for chunk in chunks)
        report.documents += 1
        report.chunks += len(chunks)
        report.embedded += stored.embedded
        report.reused += stored.reused
        log(
            f"index  {doc.key}: {len(chunks)} chunks, {stored.embedded} embedded, "
            f"{stored.reused} reused"
        )
    report.deleted = index.delete_except(live_ids)
    return report


def _available(
    manifest: Manifest, raw_dir: Path, log: Callable[[str], None]
) -> list[SourceDocument]:
    """All documents, without the optional ones that could not be downloaded."""
    found = []
    for doc in manifest.documents:
        if doc.optional and not doc.raw_path(raw_dir).exists():
            log(f"skip   {doc.key}: not downloaded")
        else:
            found.append(doc)
    return found


def _raw_file(doc: SourceDocument, raw_dir: Path) -> Path:
    path = doc.raw_path(raw_dir)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run `authpilot fetch` first.")
    return path
