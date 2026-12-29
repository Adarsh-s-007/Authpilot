"""Find the policy text for a request.

Two questions need two kinds of retrieval. "Is authorization required?" is answered by one row of
the payer's list, so that row is looked up by code. "Which criteria apply?" is answered by prose,
so the policies that cover the code are searched. Each stage can be switched off to measure it.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace

from authpilot.retrieval.embed import Reranker
from authpilot.retrieval.rewrite import Glossary
from authpilot.retrieval.store import PolicyIndex, Scope
from authpilot.schemas import (
    Chunk,
    Diagnosis,
    DocKind,
    PARequest,
    Retrieval,
    RetrievedChunk,
)

CRITERIA_KINDS = tuple(kind for kind in DocKind if kind is not DocKind.PA_LIST)
# Reranking 50 candidates found nothing more on the development cases and took 2.5 times as long.
RERANK_DEPTH = 20
MAX_LIST_RESULTS = 3
# Results from the list when no row names the code. They may still explain why it is missing.
UNLISTED_RESULTS = 2
MAX_REASONS = 3


@dataclass(frozen=True)
class Stages:
    filter_in_force: bool = True
    code_lookup: bool = True
    hybrid: bool = True
    rerank: bool = True
    rewrite: bool = True


@dataclass(frozen=True)
class Query:
    terms: str  # for keyword and vector search
    question: str  # for the reranker, which is trained on questions and ranks bare terms badly


@dataclass
class Retriever:
    index: PolicyIndex
    reranker: Reranker | None = None
    glossary: Glossary | None = None
    top_k: int = 6  # policy excerpts, besides the rows of the prior-auth list
    stages: Stages = Stages()

    def retrieve(
        self, request: PARequest, diagnoses: Sequence[Diagnosis] | None = None
    ) -> Retrieval:
        """`diagnoses` are the patient's active ones, newest first. None means they are unknown."""
        if not self.stages.code_lookup:
            query = self._query(request, diagnoses)
            return Retrieval(results=self._search(query, self._scope(request), self.top_k))
        found = self.look_up(request, diagnoses)
        criteria = self.search_criteria(request, diagnoses)
        return found.model_copy(update={"results": found.results + criteria.results})

    def search_criteria(
        self, request: PARequest, diagnoses: Sequence[Diagnosis] | None = None
    ) -> Retrieval:
        """Excerpts of the policies that say when the procedure is covered."""
        policies = replace(self._scope(request), kinds=CRITERIA_KINDS)
        # Payers print the codes a policy covers. If no policy prints this one, search them all.
        covering = self.index.find(replace(policies, code=request.code, code_table=True))
        guidelines = {
            chunk.policy.doc_id
            for chunk in covering
            if chunk.policy.kind is DocKind.TREATMENT_GUIDELINE
        }
        if guidelines:  # short, and written for exactly these codes, so nothing is left out
            whole = replace(policies, doc_ids=tuple(sorted(guidelines)), code_table=False)
            chunks = self.index.find(whole)
            return Retrieval(results=[RetrievedChunk(chunk=chunk, score=1.0) for chunk in chunks])
        policies = replace(
            policies,
            doc_ids=tuple(sorted({chunk.policy.doc_id for chunk in covering})),
            code_table=False,
        )
        query = self._query(request, diagnoses)
        return Retrieval(results=self._search(query, policies, self.top_k))

    def _scope(self, request: PARequest) -> Scope:
        if not self.stages.filter_in_force:
            return Scope()
        return Scope(request.payer, request.lob, request.date_of_service)

    def _query(self, request: PARequest, diagnoses: Sequence[Diagnosis] | None) -> Query:
        if not (self.stages.rewrite and self.glossary):
            words = "prior authorization and coverage criteria"
            return Query(
                terms=f"{request.procedure} (CPT {request.code}) {words}",
                question=f"When is {request.procedure} medically necessary?",
            )
        # Guidelines are organized by condition, so the diagnosis helps to pick the right section.
        reasons = [diagnosis.name for diagnosis in (diagnoses or [])[:MAX_REASONS]]
        terms = self.glossary.expand("; ".join([request.procedure, *reasons]))
        purpose = f" for {', '.join(reasons)}" if reasons else ""
        return Query(
            terms=f"{terms} (CPT {request.code})",
            question=(
                f"When is {self.glossary.expand(request.procedure)} medically necessary{purpose}?"
            ),
        )

    def _search(self, query: Query, scope: Scope, limit: int) -> list[RetrievedChunk]:
        reranker = self.reranker if self.stages.rerank else None
        results = self.index.search(
            query.terms,
            limit=RERANK_DEPTH if reranker else limit,
            scope=scope,
            hybrid=self.stages.hybrid,
        )
        if not reranker or not results:
            return results[:limit]
        scores = reranker.score(query.question, [item.chunk.search_text for item in results])
        ranked = sorted(zip(scores, results, strict=True), key=lambda pair: pair[0], reverse=True)
        return [RetrievedChunk(chunk=item.chunk, score=score) for score, item in ranked[:limit]]

    def look_up(
        self, request: PARequest, diagnoses: Sequence[Diagnosis] | None = None
    ) -> Retrieval:
        """Rows of the prior-auth list that name the code, and the diagnosis lists they refer to."""
        in_list = replace(self._scope(request), kinds=(DocKind.PA_LIST,))
        rows = self.index.find(replace(in_list, code=request.code))[:MAX_LIST_RESULTS]
        if not rows:
            # Not reranked: the reranker's question is about criteria, which the list does not hold.
            results = self.index.search(
                self._query(request, diagnoses).terms,
                limit=UNLISTED_RESULTS,
                scope=in_list,
                hybrid=self.stages.hybrid,
            )
            lists = [results[0].chunk.policy] if results else self.index.policies(in_list)
            facts = [
                f"The complete {policy.title}, version {policy.version}, does not name code "
                f"{request.code}."
                for policy in lists
            ]
            return Retrieval(results=results, facts=facts)

        facts = [f"{_place(row)} names code {request.code}." for row in rows]
        for specialty in dict.fromkeys(row.specialty for row in rows if row.specialty):
            rules = self.index.find(replace(in_list, specialty=specialty))
            rows += [rule for rule in rules if not rule.codes]
        diagnosis_listed = {}
        for row in list({row.group: row for row in rows if row.group}.values()):
            same_row = self.index.find(replace(in_list, groups=(row.group,)))
            in_row = [chunk for chunk in same_row if chunk.diagnoses]
            if not in_row or diagnoses is None:
                continue
            printed = {code for chunk in in_row for code in chunk.diagnoses}
            diagnosis_listed[row.group] = any(d.code in printed for d in diagnoses)
            for diagnosis in diagnoses:
                code, name = diagnosis.code, diagnosis.name
                listed_in = next((chunk for chunk in in_row if code in chunk.diagnoses), None)
                verb = "is" if listed_in else "is not"
                facts.append(
                    f"The diagnosis {code} ({name}) {verb} among the diagnosis codes that the row "
                    f"{row.section!r} prints."
                )
                if listed_in and listed_in not in rows:
                    rows.append(listed_in)
        return Retrieval(
            results=[RetrievedChunk(chunk=row, score=1.0) for row in rows],
            facts=facts,
            diagnosis_listed=diagnosis_listed,
        )


def _place(chunk: Chunk) -> str:
    return (
        f"{chunk.policy.title}, version {chunk.policy.version}, {chunk.locator}, "
        f"row {chunk.section!r}"
    )
