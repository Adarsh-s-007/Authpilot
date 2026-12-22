import json
from datetime import date
from pathlib import Path

import httpx
import pytest
from conftest import make_policy

from authpilot.config import Settings
from authpilot.ingest.chunk import chunk_pages
from authpilot.ingest.fetch import fetch_corpus, read_lock
from authpilot.ingest.manifest import Manifest, SourceDocument, _check_versions, load_manifest
from authpilot.ingest.parse import UnexpectedContentError, load_sections, parse_pages
from authpilot.schemas import DocKind, Page


def ncd_body(text: str, notes: str = "") -> bytes:
    record = {
        "document_display_id": "240.4",
        "title": "CPAP",
        "item_service_description": "",
        "indications_limitations": text,
    }
    return json.dumps({"meta": {"notes": notes}, "data": [record]}).encode()


def ncd_document(**changes) -> SourceDocument:
    return SourceDocument(policy=make_policy(doc_id="cms/ncd-1", kind=DocKind.NCD), **changes)


def test_repository_manifest_picks_the_version_in_force():
    manifest = load_manifest(Settings(_env_file=None).manifest_path)
    versions = {
        day: manifest.in_force("uhc/pa-requirements", day)
        for day in (date(2026, 10, 31), date(2026, 11, 30), date(2026, 12, 1))
    }
    assert versions[date(2026, 10, 31)] is None
    assert versions[date(2026, 11, 30)].policy.version == "2026-11-01"
    assert versions[date(2026, 12, 1)].policy.version == "2026-12-01"


@pytest.mark.parametrize("old_end", [None, date(2026, 12, 1)])
def test_overlapping_versions_are_rejected(old_end):
    old = SourceDocument(make_policy("v1", date(2026, 11, 1), old_end))
    with pytest.raises(ValueError, match="overlap"):
        _check_versions([old, SourceDocument(make_policy("v2"))])


def test_parse_removes_double_escaped_html(tmp_path):
    path = tmp_path / "ncd.json"
    path.write_bytes(ncd_body("&lt;p&gt;AHI &amp;ge; 15&lt;&sol;p&gt;&lt;p&gt;Next&lt;&sol;p&gt;"))
    [page] = parse_pages(ncd_document(expect=("AHI ≥ 15",)), path)
    assert page.text.endswith("AHI ≥ 15\nNext")
    assert page.locator == "Indications and Limitations of Coverage"


def test_parse_rejects_a_file_that_is_not_the_expected_version(tmp_path):
    path = tmp_path / "ncd.json"
    path.write_bytes(ncd_body("Effective January 1, 2027"))
    with pytest.raises(UnexpectedContentError, match="Effective December 1, 2026"):
        load_sections(ncd_document(expect=("Effective December 1, 2026",)), path, tmp_path)


def test_fetch_locks_content_and_reports_revisions(tmp_path):
    body = ncd_body("first")
    client = httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, content=body))
    )
    lock = tmp_path / "lock.json"

    def fetch():
        return fetch_corpus(
            Manifest({}, [ncd_document()]),
            tmp_path / "raw",
            lock,
            client=client,
            force=True,
            delay_s=0,
            log=lambda _: None,
        )

    assert fetch() == []
    first = read_lock(lock)["cms/ncd-1@v2"]

    body = ncd_body("first", notes="the API envelope changed, the policy did not")
    assert fetch() == []
    assert read_lock(lock)["cms/ncd-1@v2"] == first

    body = ncd_body("second")
    assert fetch() == ["cms/ncd-1@v2"]
    assert read_lock(lock)["cms/ncd-1@v2"]["sha256"] != first["sha256"]


def test_fetch_works_with_a_read_only_lock(tmp_path, monkeypatch):
    # The container image ships the lock file, and its user cannot write to it.
    body = ncd_body("first")
    client = httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, content=body))
    )
    lock, log = tmp_path / "lock.json", []

    def fetch():
        return fetch_corpus(
            Manifest({}, [ncd_document()]),
            tmp_path / "raw",
            lock,
            client=client,
            force=True,
            delay_s=0,
            log=log.append,
        )

    fetch()
    locked = lock.read_bytes()

    def refuse(self, *args, **kwargs):
        raise PermissionError(13, "Permission denied", str(self))

    monkeypatch.setattr(Path, "write_text", refuse)
    assert fetch() == []
    assert not any("read-only" in line for line in log)

    body = ncd_body("second")
    assert fetch() == ["cms/ncd-1@v2"]
    assert any("read-only" in line for line in log)
    assert lock.read_bytes() == locked


def test_fetch_rejects_an_error_page_served_as_a_pdf(tmp_path):
    client = httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, content=b"<html>Not found"))
    )
    manifest = Manifest({}, [SourceDocument(make_policy())])
    with pytest.raises(ValueError, match="did not return a PDF"):
        fetch_corpus(manifest, tmp_path, tmp_path / "lock.json", client=client, log=lambda _: None)


def test_chunks_cover_the_text_and_keep_codes_whole():
    codes = [str(70000 + i) for i in range(600)]
    pages = [
        Page(locator="p. 1", number=1, text=" ".join(codes)),
        Page(locator="p. 2", number=2, text="99999"),
    ]
    chunks = chunk_pages(make_policy(), pages, size=200, overlap=30)

    assert {code for chunk in chunks for code in chunk.codes} == {*codes, "99999"}
    assert all(len(chunk.text) <= 200 for chunk in chunks)
    assert [chunk.text for chunk in chunks if chunk.pages == [2]] == ["99999"]
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)


def test_codes_include_hcpcs_and_category_three():
    [chunk] = chunk_pages(
        make_policy(), [Page(locator="p. 1", number=1, text="E0748, 0633T, 72148, 1234 and 123456")]
    )
    assert chunk.codes == ["0633T", "72148", "E0748"]
