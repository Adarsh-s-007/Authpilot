"""Baseline RAG: one dense search, one model call, then checks on every citation."""

import re
from dataclasses import dataclass

from authpilot.fhir.record import PatientRecord, RecordSource
from authpilot.rag.llm import ChatModel
from authpilot.rag.prompt import SYSTEM_PROMPT, DraftCheck, build_query, build_user_prompt
from authpilot.retrieval.store import PolicyIndex
from authpilot.schemas import (
    CheckResult,
    CriterionResult,
    PARequest,
    PolicyCitation,
    RequirementAnswer,
    RequirementStatus,
    RetrievedChunk,
    Verdict,
)

NOT_FOUND_MESSAGE = "No in-force policy text settles this. Check with the payer."


@dataclass
class BaselineRAG:
    index: PolicyIndex
    model: ChatModel
    records: RecordSource
    top_k: int = 5
    # Off only when measuring what the payer and date filter is worth.
    filter_in_force: bool = True

    def retrieve(self, request: PARequest) -> list[RetrievedChunk]:
        if not self.filter_in_force:
            return self.index.search(build_query(request), limit=self.top_k)
        return self.index.search(
            build_query(request),
            limit=self.top_k,
            payer=request.payer,
            lob=request.lob,
            in_force_on=request.date_of_service,
        )

    def check(self, request: PARequest) -> CheckResult:
        record = None
        if request.patient_id:
            record = self.records.get(request.patient_id).as_of(request.date_of_service)
        retrieved = self.retrieve(request)
        if not retrieved:
            return CheckResult(
                request=request,
                requirement=_not_found(),
                criteria=[],
                retrieved=[],
                model="none",
            )
        result = self.model.generate(
            SYSTEM_PROMPT, build_user_prompt(request, retrieved, record), DraftCheck
        )
        requirement, criteria, warnings = verify(result.output, retrieved, record)
        return CheckResult(
            request=request,
            requirement=requirement,
            criteria=criteria,
            retrieved=[item.chunk.chunk_id for item in retrieved],
            warnings=warnings,
            model=result.model,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
        )


def verify(
    draft: DraftCheck, retrieved: list[RetrievedChunk], record: PatientRecord | None
) -> tuple[RequirementAnswer, list[CriterionResult], list[str]]:
    """Keep only claims whose citations exist. This runs in code, not in the prompt."""
    warnings: list[str] = []

    citations = _resolve(draft.requirement.excerpts, retrieved)
    if draft.requirement.status is RequirementStatus.NOT_FOUND:
        requirement = _not_found(draft.requirement.rationale)
    elif not citations:
        warnings.append(
            f"Requirement answer '{draft.requirement.status}' had no valid citation and was "
            "changed to 'not_found'."
        )
        requirement = _not_found()
    else:
        requirement = RequirementAnswer(
            status=draft.requirement.status,
            rationale=draft.requirement.rationale,
            citations=citations,
        )

    criteria: list[CriterionResult] = []
    known = record.references if record else set()
    for item in draft.criteria:
        citations = _resolve(item.excerpts, retrieved)
        if not citations:
            warnings.append(f"Dropped a criterion with no valid policy citation: {item.criterion}")
            continue
        evidence = _known_references(item.evidence, known)
        verdict = item.verdict
        if verdict is not Verdict.MISSING_EVIDENCE and not evidence:
            warnings.append(
                f"Changed '{verdict}' to 'missing_evidence', no valid chart entry was cited: "
                f"{item.criterion}"
            )
            verdict = Verdict.MISSING_EVIDENCE
        criteria.append(
            CriterionResult(
                criterion=item.criterion,
                verdict=verdict,
                rationale=item.rationale,
                citations=citations,
                evidence=evidence,
            )
        )
    return requirement, criteria, warnings


def _resolve(numbers: list[int], retrieved: list[RetrievedChunk]) -> list[PolicyCitation]:
    citations = []
    for number in dict.fromkeys(numbers):
        if 1 <= number <= len(retrieved):
            chunk = retrieved[number - 1].chunk
            citations.append(
                PolicyCitation(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.policy.doc_id,
                    version=chunk.policy.version,
                    title=chunk.policy.title,
                    locator=chunk.locator,
                    source_url=chunk.policy.source_url,
                )
            )
    return citations


def _known_references(cited: list[str], known: set[str]) -> list[str]:
    """Models may copy the whole chart line, so take the reference it starts with."""
    found = [re.match(r"\[?(\w+/[A-Za-z0-9.-]+)", text.strip()) for text in cited]
    return [ref for ref in dict.fromkeys(m.group(1) for m in found if m) if ref in known]


def _not_found(rationale: str = "") -> RequirementAnswer:
    return RequirementAnswer(
        status=RequirementStatus.NOT_FOUND,
        rationale=f"{rationale} {NOT_FOUND_MESSAGE}".strip(),
        citations=[],
    )
