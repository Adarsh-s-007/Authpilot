from datetime import date

from conftest import make_policy

from authpilot.ingest.chunk import chunk_pages, chunk_sections
from authpilot.ingest.sections import Block, Section
from authpilot.retrieval.store import Scope
from authpilot.schemas import LineOfBusiness, Page


def versions(results):
    return {(r.chunk.policy.doc_id, r.chunk.policy.version) for r in results}


def test_search_returns_only_versions_in_force(index):
    def search(day):
        return versions(index.search("15830", limit=10, scope=Scope("uhc", in_force_on=day)))

    assert search(date(2026, 11, 30)) == {("uhc/pa-list", "v1")}
    assert search(date(2026, 12, 1)) == {("uhc/pa-list", "v2")}
    assert search(date(2026, 10, 31)) == set()


def test_search_filters_by_payer_and_line_of_business(index):
    day = date(2026, 12, 22)
    medicare = index.search("CPAP", limit=10, scope=Scope(None, LineOfBusiness.MEDICARE, day))
    assert versions(medicare) == {("cms/ncd", "3")}
    assert index.search("MRI", limit=10, scope=Scope("aetna", in_force_on=day)) == []


def test_only_changed_chunks_are_embedded_again(index, embedder):
    def store(*texts, policy=None):
        pages = [Page(locator=f"p. {n}", number=n, text=t) for n, t in enumerate(texts, start=1)]
        embedder.embedded.clear()
        return index.upsert(chunk_pages(policy or make_policy("v9", doc_id="uhc/other"), pages))

    assert store("first page", "second page") == (2, 0)
    assert store("first page", "second page") == (0, 0)
    assert store("first page", "revised page") == (1, 0)
    assert embedder.embedded == ["revised page"]


def test_a_new_version_embeds_only_the_text_that_no_version_has(index, embedder):
    def store(version, *texts):
        pages = [Page(locator=f"p. {n}", number=n, text=t) for n, t in enumerate(texts, start=1)]
        policy = make_policy(version, doc_id="uhc/other", start=START[version], end=END[version])
        embedder.embedded.clear()
        return index.upsert(chunk_pages(policy, pages))

    START = {"v1": date(2026, 11, 1), "v2": date(2026, 12, 1)}
    END = {"v1": date(2026, 11, 30), "v2": None}
    assert store("v1", "six weeks of therapy", "no fever") == (2, 0)
    # The new version moves one page, repeats it, and changes the other.
    assert store("v2", "no fever", "eight weeks of therapy", "no fever") == (1, 2)
    assert embedder.embedded == ["eight weeks of therapy"]

    def closest(query, day):
        scope = Scope("uhc", in_force_on=day, doc_ids=("uhc/other",))
        found = index.search(query, limit=1, scope=scope, hybrid=True)[0].chunk
        return found.policy.version, found.text

    assert closest("fever", date(2026, 12, 5)) == ("v2", "no fever")
    assert closest("weeks of therapy", date(2026, 12, 5)) == ("v2", "eight weeks of therapy")
    assert closest("weeks of therapy", date(2026, 11, 5)) == ("v1", "six weeks of therapy")


def test_changed_dates_are_stored_without_embedding(index):
    closed = make_policy("v2", end=date(2026, 12, 31))
    page = Page(locator="p. 1", number=1, text="Lumbar MRI 72148 prior authorization required")
    assert index.upsert(chunk_pages(closed, [page])) == (0, 0)
    assert index.search("72148", limit=5, scope=Scope("uhc", in_force_on=date(2027, 1, 1))) == []


def test_the_fingerprint_changes_with_the_text_of_the_policies_in_scope_only(index):
    december = Scope("uhc", in_force_on=date(2026, 12, 22))
    before = index.fingerprint(december)
    assert before == index.fingerprint(december)
    assert before != index.fingerprint(Scope("uhc", in_force_on=date(2026, 11, 30)))

    other_payer = make_policy("4", doc_id="cms/other", payer="cms")
    index.upsert(chunk_pages(other_payer, [Page(locator="p. 1", number=1, text="New CMS text")]))
    assert index.fingerprint(december) == before

    # The same document and version, parsed again with another result.
    page = Page(locator="p. 1", number=1, text="Lumbar MRI 72148 no longer needs authorization")
    index.upsert(chunk_pages(make_policy("v2"), [page]))
    assert index.fingerprint(december) != before


def test_chunks_removed_from_the_corpus_are_deleted(index):
    [keep] = index.find(Scope(code="72148"))
    assert index.delete_except({keep.chunk_id}) == 2
    assert index.count() == 1


def test_hybrid_search_finds_an_exact_term_that_dense_search_ranks_low(index):
    scope = Scope(in_force_on=date(2026, 12, 22))
    query = "criteria for 72148"  # shares "criteria for" with the Medicare policy
    assert index.search(query, limit=1, scope=scope)[0].chunk.policy.payer == "cms"
    fused = index.search(query, limit=5, scope=scope, hybrid=True)
    assert {item.chunk.policy.payer for item in fused} == {"cms", "uhc"}


def test_lookup_finds_only_chunks_that_list_the_code(index):
    [chunk] = index.find(Scope(code="15830"))
    assert chunk.policy.version == "v1"
    assert index.find(Scope(code="15830", in_force_on=date(2026, 12, 22))) == []


def test_rows_that_are_only_looked_up_do_not_change_a_search(index, embedder):
    scope = Scope(in_force_on=date(2026, 12, 22))
    before = index.search("lumbar MRI authorization", limit=5, scope=scope, hybrid=True)
    embedder.embedded.clear()
    row = Section(
        path=["Lumbar MRI authorization"],
        blocks=[Block(text="J3242", page=2, kind="codes")],
        group="row-1",
        lookup_only=True,
    )
    policy = make_policy("2027-01", doc_id="cigna/list", payer="cigna", title="Cigna list")
    stored = index.upsert(chunk_sections(policy, [row]))

    assert (stored.embedded, stored.reused, embedder.embedded) == (0, 0, [])
    assert index.search("lumbar MRI authorization", limit=5, scope=scope, hybrid=True) == before
    [found] = index.find(Scope(code="J3242"))
    assert found.policy.payer == "cigna"
    assert [found.title for found in index.policies(Scope(payer="cigna"))] == ["Cigna list"]
