"""Domain model shared by ingestion, retrieval, the RAG pipeline, the API and evals."""

from datetime import date
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class LineOfBusiness(StrEnum):
    COMMERCIAL = "commercial"
    MEDICARE = "medicare"
    PUBLIC = "public"  # a government scheme outside the US
    PRIVATE = "private"  # an insurer in India whose rules are not known, only its form


class DocKind(StrEnum):
    PA_LIST = "pa_list"  # which codes need prior authorization
    MEDICAL_POLICY = "medical_policy"  # clinical criteria for a procedure
    IMAGING_GUIDELINE = "imaging_guideline"
    NCD = "ncd"  # CMS National Coverage Determination
    TREATMENT_GUIDELINE = "treatment_guideline"  # the documents and findings a request needs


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
    section: str = Field(default="", description="Heading trail inside the policy")
    locator: str
    # Every page the text comes from. A rule and its codes can be printed on different pages.
    pages: list[int] = Field(default_factory=list)
    text: str
    codes: list[str] = Field(default_factory=list, description="Procedure codes")
    diagnoses: list[str] = Field(default_factory=list, description="ICD-10 codes in a list rule")
    # A policy's table of covered codes, used to pick the policy and never shown as an excerpt.
    code_table: bool = False
    # Chunks cut from one row of the prior-auth list share this.
    group: str | None = None
    # Holds codes and dates but no words, so only a lookup by code finds it. In the word search, a
    # few thousand such rows would change how much every other word counts, for all payers.
    lookup_only: bool = False
    # Links the codes of a specialty to the rule for it, if the payer prints them apart.
    specialty: str | None = None
    content_hash: str

    @property
    def section_id(self) -> str:
        """Shared by the parts of one section. A long section is stored in several."""
        return self.chunk_id.rsplit(".", 1)[0]

    @property
    def search_text(self) -> str:
        """What the search indexes see. The title says what a section's text is about."""
        return f"{self.policy.title}\n{self.text}" if self.section else self.text


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float


class Diagnosis(BaseModel):
    code: str = Field(description="ICD-10 code")
    name: str


class Retrieval(BaseModel):
    results: list[RetrievedChunk] = Field(default_factory=list)
    facts: list[str] = Field(
        default_factory=list, description="What an exact search of the prior-auth list established"
    )
    diagnosis_listed: dict[str, bool] = Field(
        default_factory=dict,
        description="For each row (by `group`) that prints diagnosis codes, whether the patient "
        "has one of them. Empty when the patient's diagnoses are not known.",
    )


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
    code: str | None = Field(
        default=None, description="CPT or HCPCS code. Without it, `procedure` must be a known name."
    )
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

    @classmethod
    def of(cls, chunk: Chunk) -> "PolicyCitation":
        return cls(
            chunk_id=chunk.chunk_id,
            doc_id=chunk.policy.doc_id,
            version=chunk.policy.version,
            title=chunk.policy.title,
            locator=chunk.locator,
            source_url=chunk.policy.source_url,
        )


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


class ModelCall(BaseModel):
    """What one call used. `model` is the one that answered, which a fallback can change."""

    task: str
    model: str
    input_tokens: int
    output_tokens: int
    seconds: float
    cached: bool = False


class CheckResult(BaseModel):
    """The answer shown to staff. It informs a human and never decides or submits anything."""

    request: PARequest
    requirement: RequirementAnswer
    criteria: list[CriterionResult]
    retrieved: list[str] = Field(description="Chunk IDs shown to the model")
    facts: list[str] = Field(
        default_factory=list, description="What an exact search of the prior-auth list established"
    )
    warnings: list[str] = Field(default_factory=list)
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    calls: list[ModelCall] = Field(
        default_factory=list, description="Every model call: the task, model, tokens and time"
    )
    from_cache: bool = Field(
        default=False, description="The same question was answered before, under the same policies"
    )
    human_review_required: bool = True
