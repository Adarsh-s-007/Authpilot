"""The four MCP servers. The agent uses them in-process, and other MCP clients over stdio.

None of them can change a chart or send a request to a payer.
"""

from datetime import date
from typing import Annotated

from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel, Field

from authpilot.codes import CodeBook, CodeInfo
from authpilot.drafting import RequestDraft, draft_request
from authpilot.fhir.record import PatientNotFoundError, PatientRecord
from authpilot.guardrails.redaction import RedactedRecords
from authpilot.retrieval.retriever import Retriever
from authpilot.retrieval.store import Scope
from authpilot.schemas import CheckResult, Chunk, Diagnosis, PARequest, Retrieval

READ_ONLY = "Read-only."


class Chart(BaseModel):
    """FHIR R4 resources. `patient` is missing if there is no such patient."""

    patient: dict | None = None
    resources: list[dict] = Field(default_factory=list)

    @classmethod
    def of(cls, record: PatientRecord) -> "Chart":
        return cls(patient=record.patient, resources=record.resources)

    def to_record(self) -> PatientRecord:
        return PatientRecord(self.patient, self.resources)


class CleanText(BaseModel):
    text: str


class CodeAnswer(BaseModel):
    """`info` is missing if the code or the name is not known."""

    info: CodeInfo | None = None


class PolicyText(BaseModel):
    chunks: list[Chunk]


def fhir_server(records: RedactedRecords) -> MCPServer:
    """The only place that knows who a patient is. What it returns has the identifiers removed."""
    server = MCPServer(
        "fhir", instructions=f"Patient charts from a FHIR R4 server. {READ_ONLY}", log_level="ERROR"
    )

    @server.tool()
    def get_chart(
        patient_id: Annotated[str, Field(description="Patient number, such as 1042")],
        as_of: Annotated[date, Field(description="Leaves out entries dated after this day")],
    ) -> Chart:
        """Get the patient's Conditions, Procedures, MedicationRequests and Observations."""
        try:
            return Chart.of(records.get(patient_id).as_of(as_of))
        except PatientNotFoundError:
            return Chart()

    @server.tool()
    def hide_identifiers(
        message: Annotated[str, Field(description="What a coordinator wrote")],
        patient_id: Annotated[str | None, Field(description="Whom it is about, if known")] = None,
    ) -> CleanText:
        """Remove names, addresses, contact details and ID numbers from a message."""
        return CleanText(text=records.clean(message, patient_id))

    return server


def policy_search_server(retriever: Retriever) -> MCPServer:
    server = MCPServer(
        "policy-search",
        instructions=f"Payer policies in force on a date of service. {READ_ONLY}",
        log_level="ERROR",
    )

    @server.tool()
    def read_list(request: PARequest, diagnoses: list[Diagnosis] | None = None) -> Retrieval:
        """Find the rows of the payer's prior-authorization list that name the code."""
        return retriever.look_up(request, diagnoses)

    @server.tool()
    def search_policy(request: PARequest, diagnoses: list[Diagnosis] | None = None) -> Retrieval:
        """Find the policy text on when the procedure is covered."""
        return retriever.search_criteria(request, diagnoses)

    @server.tool()
    def get_policy(
        doc_id: str, on: Annotated[date, Field(description="Date of service")]
    ) -> PolicyText:
        """Get the whole text of the policy version in force, without its code tables."""
        scope = Scope(in_force_on=on, doc_ids=(doc_id,), code_table=False)
        return PolicyText(chunks=retriever.index.find(scope))

    @server.tool()
    def get_section(
        doc_id: str,
        on: Annotated[date, Field(description="Date of service")],
        section: Annotated[str, Field(description='Section number, such as "SP-1.2"')],
    ) -> PolicyText:
        """Get the text of a numbered guideline section that another section refers to."""
        chunks = retriever.index.find(Scope(in_force_on=on, doc_ids=(doc_id,), code_table=False))
        return PolicyText(chunks=[chunk for chunk in chunks if f"({section})" in chunk.section])

    return server


def code_lookup_server(codes: CodeBook) -> MCPServer:
    server = MCPServer(
        "code-lookup",
        instructions=(
            "Procedure codes. HCPCS names come from CMS. CPT codes have an everyday name or none, "
            f"because the AMA owns their descriptions. {READ_ONLY}"
        ),
        log_level="ERROR",
    )

    @server.tool()
    def describe_code(code: Annotated[str, Field(description="CPT or HCPCS code")]) -> CodeAnswer:
        """Say which code system a code belongs to and what it is called."""
        return CodeAnswer(info=codes.describe(code))

    @server.tool()
    def find_code(
        procedure: Annotated[str, Field(description='Everyday name, such as "lumbar MRI"')],
        payer: Annotated[str | None, Field(description="PM-JAY has codes of its own")] = None,
    ) -> CodeAnswer:
        """Find the code of a procedure. Only an exact name counts."""
        return CodeAnswer(info=codes.find(procedure, payer))

    return server


def request_drafter_server() -> MCPServer:
    server = MCPServer(
        "request-drafter",
        instructions=(
            "Drafts prior authorization requests for a person to review. It cannot submit them."
        ),
        log_level="ERROR",
    )

    @server.tool()
    def draft(
        check: CheckResult,
        chart: Chart,
        code: CodeInfo,
        payer_name: str,
        site: Annotated[str | None, Field(description='Such as "home" or "office"')] = None,
    ) -> RequestDraft:
        """Write a summary and a FHIR preauthorization Claim with the status `draft`."""
        return draft_request(check, chart.to_record(), code, payer_name, site)

    return server
