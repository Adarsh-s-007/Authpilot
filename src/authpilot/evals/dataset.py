"""Load the golden set and check its labels against the policies and patients they cite."""

from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from authpilot.schemas import Chunk, LineOfBusiness, PARequest, RequirementStatus, Verdict

DEFAULT_REQUEST = {
    "payer": "uhc",
    "lob": LineOfBusiness.COMMERCIAL,
    "date_of_service": date(2026, 12, 22),
}


class _Label(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Source(_Label):
    """Where the policy states the answer. Independent of how the policy is chunked."""

    doc: str
    version: str
    anchor: str
    page: int | None = None

    def matches(self, chunk: Chunk) -> bool:
        return (
            chunk.policy.doc_id == self.doc
            and chunk.policy.version == self.version
            and (self.page is None or self.page in chunk.pages)
            and _normalize(self.anchor) in _normalize(chunk.text)
        )


class GoldCriterion(_Label):
    text: str
    verdict: Verdict
    evidence: list[str] = Field(default_factory=list)
    optional: bool = False


class Expected(_Label):
    requirement: RequirementStatus
    criteria: list[GoldCriterion] | None = None
    sources: list[Source] = Field(default_factory=list)


class GoldenCase(_Label):
    id: str
    request: PARequest
    expected: Expected
    tags: list[str] = Field(default_factory=list)
    note: str | None = None
    reviewed_by: str | None = None


def load_cases(path: Path) -> list[GoldenCase]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))["cases"]
    cases = [
        GoldenCase.model_validate({**item, "request": {**DEFAULT_REQUEST, **item["request"]}})
        for item in raw
    ]
    ids = [case.id for case in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate case id in the golden set")
    return cases


def load_anchors(path: Path = Path("evals/golden/anchors.yaml")) -> dict[str, list[str]]:
    """Policy phrases that identify each expected criterion, by the text of its label."""
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def states_criterion(text: str, anchors: list[str]) -> bool:
    """Whether a reported criterion quotes the policy text that a label stands for."""
    return any(_normalize(anchor) in _normalize(text) for anchor in anchors)


def states(text: str, criterion: str) -> bool:
    """Whether a policy text has every line of a criterion. Bullets do not count."""
    lines = (line.strip().removeprefix("- ") for line in criterion.splitlines())
    return all(_normalize(line) in _normalize(text) for line in lines)


def find_label_errors(
    cases: list[GoldenCase],
    chunks: list[Chunk],
    references: dict[str, set[str]],
    anchors: dict[str, list[str]],
) -> list[str]:
    """Labels that point at text or chart entries that do not exist.

    `references` maps a patient number to the FHIR references in that patient's chart.
    """
    errors = []
    for case in cases:
        for source in case.expected.sources:
            hits = [chunk for chunk in chunks if source.matches(chunk)]
            if not hits:
                errors.append(f"{case.id}: no chunk matches {source}")
            elif not hits[0].policy.in_force(case.request.date_of_service):
                errors.append(f"{case.id}: {source.doc}@{source.version} was not in force")
        patient = case.request.patient_id
        if patient and patient not in references:
            errors.append(f"{case.id}: unknown patient {patient}")
            continue
        cited = {(source.doc, source.version) for source in case.expected.sources}
        policy = "\n".join(c.text for c in chunks if (c.policy.doc_id, c.policy.version) in cited)
        for criterion in case.expected.criteria or []:
            if not states_criterion(policy, anchors.get(criterion.text, [])):
                errors.append(f"{case.id}: no anchor in the cited policy for '{criterion.text}'")
            for reference in criterion.evidence:
                if reference not in references.get(patient or "", set()):
                    errors.append(f"{case.id}: {reference} is not in the chart")
            if not criterion.evidence and criterion.verdict is not Verdict.MISSING_EVIDENCE:
                errors.append(f"{case.id}: '{criterion.text}' has no evidence")
    return errors


def _normalize(text: str) -> str:
    # PDF parsers disagree about spaces, and this must not depend on the parser.
    return "".join(text.lower().split())
