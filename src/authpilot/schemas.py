"""Domain model shared by ingestion, retrieval, the RAG pipeline, the API and evals."""

from datetime import date
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class LineOfBusiness(StrEnum):
    COMMERCIAL = "commercial"
    MEDICARE = "medicare"


class DocKind(StrEnum):
    PA_LIST = "pa_list"  # which codes need prior authorization
    MEDICAL_POLICY = "medical_policy"  # clinical criteria for a procedure
    IMAGING_GUIDELINE = "imaging_guideline"
    NCD = "ncd"  # CMS National Coverage Determination


class PolicyVersion(BaseModel):
    """One dated version of one policy. `effective_end` is the last day in force."""

    model_config = ConfigDict(frozen=True)

    doc_id: str
    version: str
    title: str
    payer: str
    lob: LineOfBusiness
    kind: DocKind
    effective_date: date
    effective_end: date | None = None
    source_url: str

    def in_force(self, on: date) -> bool:
        return self.effective_date <= on and (
            self.effective_end is None or on <= self.effective_end
        )


class Page(BaseModel):
    """A citable unit of parsed text: a PDF page, or a named section of an NCD."""

    locator: str
    number: int | None = None
    text: str


class Chunk(BaseModel):
    chunk_id: str
    policy: PolicyVersion
    locator: str
    page: int | None = None
    text: str
    codes: list[str] = Field(default_factory=list)
    content_hash: str


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float


class RequirementStatus(StrEnum):
    REQUIRED = "required"
    NOT_REQUIRED = "not_required"
    # The policy makes it depend on a fact the request leaves out, such as the site of service.
    CONDITIONAL = "conditional"
    # No in-force policy text settles it. Staff must check with the payer.
    NOT_FOUND = "not_found"


class Verdict(StrEnum):
    MET = "met"
    NOT_MET = "not_met"
    MISSING_EVIDENCE = "missing_evidence"


class PARequest(BaseModel):
    """What a coordinator enters."""

    payer: str
    lob: LineOfBusiness
    code: str = Field(description="CPT or HCPCS code")
    procedure: str = Field(description="Plain-language procedure name")
    date_of_service: date
    patient_id: str | None = None
    site_of_service: str | None = None
    state: str | None = None


class PolicyCitation(BaseModel):
    chunk_id: str
    doc_id: str
    version: str
    title: str
    locator: str
    source_url: str


class RequirementAnswer(BaseModel):
    status: RequirementStatus
    rationale: str
    citations: list[PolicyCitation]


class CriterionResult(BaseModel):
    criterion: str
    verdict: Verdict
    rationale: str
    citations: list[PolicyCitation]
    evidence: list[str] = Field(description="FHIR references, such as 'Condition/abc'")


class CheckResult(BaseModel):
    """The answer shown to staff. It informs a human and never decides or submits anything."""

    request: PARequest
    requirement: RequirementAnswer
    criteria: list[CriterionResult]
    retrieved: list[str] = Field(description="Chunk IDs shown to the model")
    warnings: list[str] = Field(default_factory=list)
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    human_review_required: bool = True
