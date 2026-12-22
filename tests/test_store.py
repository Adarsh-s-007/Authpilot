from datetime import date

from conftest import make_policy

from authpilot.ingest.chunk import chunk_pages
from authpilot.schemas import LineOfBusiness, Page


def versions(results):
    return {(r.chunk.policy.doc_id, r.chunk.policy.version) for r in results}


def test_search_returns_only_versions_in_force(index):
    def search(day):
        return versions(index.search("15830", limit=10, payer="uhc", in_force_on=day))

    assert search(date(2026, 11, 30)) == {("uhc/pa-list", "v1")}
    assert search(date(2026, 12, 1)) == {("uhc/pa-list", "v2")}
    assert search(date(2026, 10, 31)) == set()


def test_search_filters_by_payer_and_line_of_business(index):
    day = date(2026, 12, 22)
    medicare = index.search("CPAP", limit=10, lob=LineOfBusiness.MEDICARE, in_force_on=day)
    assert versions(medicare) == {("cms/ncd", "3")}
    assert index.search("MRI", limit=10, payer="aetna", in_force_on=day) == []


def test_only_changed_chunks_are_embedded_again(index, embedder):
    def store(*texts, policy=None):
        pages = [Page(locator=f"p. {n}", number=n, text=t) for n, t in enumerate(texts, start=1)]
        embedder.embedded.clear()
        return index.upsert(chunk_pages(policy or make_policy("v9", doc_id="uhc/other"), pages))

    assert store("first page", "second page") == 2
    assert store("first page", "second page") == 0
    assert store("first page", "revised page") == 1
    assert embedder.embedded == ["revised page"]


def test_changed_dates_are_stored_without_embedding(index):
    closed = make_policy("v2", end=date(2026, 12, 31))
    page = Page(locator="p. 1", number=1, text="Lumbar MRI 72148 prior authorization required")
    assert index.upsert(chunk_pages(closed, [page])) == 0
    assert index.search("72148", limit=5, payer="uhc", in_force_on=date(2027, 1, 1)) == []


def test_chunks_removed_from_the_corpus_are_deleted(index):
    keep = index.search("MRI", limit=1, payer="uhc", in_force_on=date(2026, 12, 22))[0]
    assert index.delete_except({keep.chunk.chunk_id}) == 2
    assert index.count() == 1
