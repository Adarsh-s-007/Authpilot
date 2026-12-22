"""Parse, chunk and index the corpus. Unchanged chunks are not embedded again."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from authpilot.ingest.chunk import chunk_pages
from authpilot.ingest.manifest import Manifest
from authpilot.ingest.parse import parse_document
from authpilot.retrieval.store import PolicyIndex


@dataclass
class IndexReport:
    documents: int = 0
    chunks: int = 0
    embedded: int = 0
    deleted: int = 0


def index_corpus(
    manifest: Manifest, raw_dir: Path, index: PolicyIndex, log: Callable[[str], None] = print
) -> IndexReport:
    report = IndexReport()
    live_ids: set[str] = set()
    for doc in manifest.documents:
        path = doc.raw_path(raw_dir)
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing. Run `authpilot fetch` first.")
        chunks = chunk_pages(doc.policy, parse_document(doc, path))
        embedded = index.upsert(chunks)
        live_ids.update(chunk.chunk_id for chunk in chunks)
        report.documents += 1
        report.chunks += len(chunks)
        report.embedded += embedded
        log(f"index  {doc.key}: {len(chunks)} chunks, {embedded} embedded")
    report.deleted = index.delete_except(live_ids)
    return report
