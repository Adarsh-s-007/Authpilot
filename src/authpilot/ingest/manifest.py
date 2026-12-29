"""Load the corpus manifest and resolve which policy version applies on a date."""

from dataclasses import dataclass, field
from datetime import date
from itertools import pairwise
from pathlib import Path

import yaml

from authpilot.schemas import DocKind, LineOfBusiness, PolicyVersion


@dataclass(frozen=True)
class SourceDocument:
    """A policy version plus what is needed to fetch and verify it."""

    policy: PolicyVersion
    expect: tuple[str, ...] = ()
    pages: tuple[int, int] | None = None
    # How a payer's list is printed: "rules" with several codes each, "dates" for every code, or
    # PM-JAY's "packages" and the "specialties" that hold the rules for them.
    table: str = "rules"
    member: str | None = None  # the name of the file, if the URL is a zip archive
    # The site does not answer from everywhere. Without its files, the other payers still work.
    optional: bool = False

    @property
    def key(self) -> str:
        return f"{self.policy.doc_id}@{self.policy.version}"

    @property
    def is_pdf(self) -> bool:
        return self.policy.kind is not DocKind.NCD

    def raw_path(self, raw_dir: Path) -> Path:
        suffix = ".pdf" if self.is_pdf else ".json"
        return raw_dir / f"{self.policy.doc_id}@{self.policy.version}{suffix}"


@dataclass(frozen=True)
class Manifest:
    payers: dict[str, str]
    documents: list[SourceDocument] = field(default_factory=list)

    def in_force(self, doc_id: str, on: date) -> SourceDocument | None:
        for doc in self.documents:
            if doc.policy.doc_id == doc_id and doc.policy.in_force(on):
                return doc
        return None


def load_manifest(path: Path) -> Manifest:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    documents: list[SourceDocument] = []
    for doc in raw["documents"]:
        payer = raw["payers"][doc["payer"]]
        for version in doc["versions"]:
            pages = version.get("pages")
            documents.append(
                SourceDocument(
                    policy=PolicyVersion(
                        doc_id=doc["doc_id"],
                        version=version["version"],
                        title=doc["title"],
                        payer=doc["payer"],
                        lob=LineOfBusiness(payer["lob"]),
                        kind=DocKind(doc["kind"]),
                        effective_date=version["effective_date"],
                        effective_end=version.get("effective_end"),
                        source_url=payer["base_url"] + version["path"],
                    ),
                    expect=tuple(version.get("expect", ())),
                    pages=(pages[0], pages[1]) if pages else None,
                    table=doc.get("table", "rules"),
                    member=version.get("member"),
                    optional=payer.get("optional", False),
                )
            )
    _check_versions(documents)
    return Manifest(
        payers={key: value["name"] for key, value in raw["payers"].items()}, documents=documents
    )


def _check_versions(documents: list[SourceDocument]) -> None:
    """Two versions in force on one day would make every citation ambiguous."""
    by_doc: dict[str, list[PolicyVersion]] = {}
    for doc in documents:
        by_doc.setdefault(doc.policy.doc_id, []).append(doc.policy)
    for doc_id, versions in by_doc.items():
        if len({v.version for v in versions}) != len(versions):
            raise ValueError(f"{doc_id}: duplicate version label")
        for older, newer in pairwise(sorted(versions, key=lambda v: v.effective_date)):
            if older.effective_end is None or older.effective_end >= newer.effective_date:
                raise ValueError(f"{doc_id}: {older.version} and {newer.version} overlap")
