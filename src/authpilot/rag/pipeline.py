"""Answer one request: retrieve, call the model once, then check every citation."""

import re
from dataclasses import dataclass

from authpilot.fhir.record import PatientRecord, RecordSource
from authpilot.rag.llm import ChatModel
from authpilot.rag.prompt import SYSTEM_PROMPT, DraftCheck, build_user_prompt
from authpilot.retrieval.retriever import Retriever
from authpilot.schemas import (
    CheckResult,
    CriterionResult,
    DocKind,
    PARequest,
    PolicyCitation,
    RequirementAnswer,
    RequirementStatus,
    Retrieval,
    RetrievedChunk,
    Verdict,
)

NOT_FOUND_MESSAGE = "No in-force policy text settles this. Check with the payer."


class UnknownProcedureError(ValueError):
    pass


@dataclass
class RAGPipeline:
    retriever: Retriever
    model: ChatModel
    records: RecordSource

    def retrieve(self, request: PARequest) -> Retrieval:
        return self.retriever.retrieve(self._with_code(request), self._record(request))

    def check(self, request: PARequest) -> CheckResult:
        record = self._record(request)
        coded = self._with_code(request)
        retrieval = self.retriever.retrieve(coded, record)
        retrieved = retrieval.results
        if not retrieved:
            return CheckResult(
                request=coded,
                requirement=_not_found(),
                criteria=[],
                retrieved=[],
                model="none",
            )
        result = self.model.generate(
            SYSTEM_PROMPT, build_user_prompt(coded, retrieval, record), DraftCheck
        )
        requirement, criteria, warnings = verify(result.output, retrieved, record)
        if request.code is None:
            warnings.append(f"Code {coded.code} was taken from the procedure name. Confirm it.")
        return CheckResult(
            request=coded,
            requirement=requirement,
            criteria=criteria,
            retrieved=[item.chunk.chunk_id for item in retrieved],
            facts=retrieval.facts,
            warnings=warnings,
            model=result.model,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
        )

    def _record(self, request: PARequest) -> PatientRecord | None:
        if not request.patient_id:
            return None
        return self.records.get(request.patient_id).as_of(request.date_of_service)

    def _with_code(self, request: PARequest) -> PARequest:
        if request.code:
            return request
        glossary = self.retriever.glossary
        code = glossary.code_for(request.procedure) if glossary else None
        if not code:
            raise UnknownProcedureError(
                f"No code is known for {request.procedure!r}. Give the CPT or HCPCS code."
            )
        return request.model_copy(update={"code": code})


def verify(
    draft: DraftCheck, retrieved: list[RetrievedChunk], record: PatientRecord | None
) -> tuple[RequirementAnswer, list[CriterionResult], list[str]]:
    """Keep only claims whose citations exist. This runs in code, not in the prompt."""
    warnings: list[str] = []

    # Only the payer's list says whether authorization is required. A coverage policy says when the
    # service is covered, and models like to read "not covered" as "not required".
    citations = _resolve(draft.requirement.excerpts, retrieved, only=DocKind.PA_LIST)
    if draft.requirement.status is RequirementStatus.NOT_FOUND:
        requirement = _not_found(draft.requirement.rationale)
    elif not citations:
        warnings.append(
            f"Requirement answer '{draft.requirement.status}' did not cite the payer's prior "
            "authorization list and was changed to 'not_found'."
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


def _resolve(
    numbers: list[int], retrieved: list[RetrievedChunk], only: DocKind | None = None
) -> list[PolicyCitation]:
    citations = []
    for number in dict.fromkeys(numbers):
        if 1 <= number <= len(retrieved):
            chunk = retrieved[number - 1].chunk
            if only and chunk.policy.kind is not only:
                continue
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
