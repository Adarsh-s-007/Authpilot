"""Draft a prior authorization request for a person to review, complete and submit.

This is code, not a model: every word comes from the policy, the chart, the request or a verdict
that was already checked. Nothing here sends a request. The FHIR bundle follows the shape of the
Da Vinci PAS request (version 2.2.1), with two deliberate differences: the claim's status is
`draft`, and values that AuthPilot does not know are left out and listed for staff.
"""

import re
from collections.abc import Sequence
from datetime import UTC, datetime
from uuid import NAMESPACE_URL, uuid5

from pydantic import BaseModel, Field

from authpilot.codes import CodeInfo
from authpilot.fhir.record import PatientRecord, reference_of
from authpilot.schemas import (
    CheckResult,
    CriterionResult,
    Diagnosis,
    LineOfBusiness,
    PARequest,
    PolicyCitation,
    RequirementStatus,
    Verdict,
)

_PAS = "http://hl7.org/fhir/us/davinci-pas"
_TERMINOLOGY = "http://terminology.hl7.org/CodeSystem"
_X12 = "https://codesystem.x12.org/005010"
_ICD10 = "http://hl7.org/fhir/sid/icd-10-cm"
_PLACE_OF_SERVICE = (
    "https://www.cms.gov/Medicare/Coding/place-of-service-codes/Place_of_Service_Code_Set"
)
# An outpatient hospital can be 19 or 22, so staff choose that one.
_PLACES = {"ambulatory surgery center": "24", "home": "12", "office": "11", "inpatient": "21"}

_FOR_US_PAYERS = [
    "Member ID and plan",
    "Ordering and performing provider, with NPI",
    "Service type code (X12 1365)",
    "Priority. It is set to normal.",
]
# What PM-JAY's system asks for besides the documents. See chapter 4 of its user guidelines.
_FOR_PMJAY = [
    "PM-JAY ID of the patient",
    "Hospital, and that it is empanelled for this specialty",
    "Treating doctor: name, registration number, qualification and phone number",
    "Stratification and implant, if the package has them",
    "The files themselves. AuthPilot only sees that the chart mentions them.",
]

_VERDICTS = {
    Verdict.MET: "Met",
    Verdict.NOT_MET: "**Not met**",
    Verdict.MISSING_EVIDENCE: "**Missing evidence**",
}


class RequestDraft(BaseModel):
    """Not submitted, and not a decision. A person completes it and sends it."""

    packet: str = Field(description="Readable summary, in Markdown")
    bundle: dict = Field(description="FHIR R4 bundle with a draft preauthorization Claim")
    missing_documents: list[str]
    not_met: list[str] = Field(description="Criteria that the chart contradicts")
    to_complete: list[str] = Field(description="What AuthPilot does not know")


def draft_request(
    check: CheckResult,
    record: PatientRecord,
    code: CodeInfo,
    payer_name: str,
    site: str | None = None,
    created: datetime | None = None,
) -> RequestDraft:
    """`site` is the recognized kind of site, such as "home"."""
    created = created or datetime.now(UTC)
    cited = {reference for item in check.criteria for reference in item.evidence}
    diagnoses = _relevant_diagnoses(record, cited)
    in_india = check.request.lob is LineOfBusiness.PUBLIC
    to_complete = list(_FOR_PMJAY if in_india else _FOR_US_PAYERS)
    if site not in _PLACES and not in_india:
        to_complete.append("Place of service")
    if not diagnoses:
        to_complete.append("Diagnosis (ICD-10). The chart has no active coded one.")
    missing = [_one_line(c) for c in check.criteria if c.verdict is Verdict.MISSING_EVIDENCE]
    return RequestDraft(
        packet=_packet(check, record, code, payer_name, diagnoses, to_complete),
        bundle=_bundle(check.request, record, code, payer_name, diagnoses, cited, site, created),
        missing_documents=[f"Documentation that shows: {text}" for text in missing],
        not_met=[_one_line(c) for c in check.criteria if c.verdict is Verdict.NOT_MET],
        to_complete=to_complete,
    )


def _relevant_diagnoses(record: PatientRecord, cited: set[str]) -> list[Diagnosis]:
    """Coded conditions that a criterion relies on, or else the newest one."""
    used = PatientRecord(
        record.patient, [r for r in record.resources if reference_of(r) in cited]
    ).diagnoses
    return used or record.diagnoses[:1]


def _bundle(
    request: PARequest,
    record: PatientRecord,
    code: CodeInfo,
    payer_name: str,
    diagnoses: Sequence[Diagnosis],
    cited: set[str],
    site: str | None,
    created: datetime,
) -> dict:
    patient = record.patient
    evidence = [r for r in record.resources if reference_of(r) in cited]
    # The same request always gets the same identifier.
    key = f"{request.payer}/{request.code}/{request.date_of_service}/{patient['id']}"
    identifier = {"system": "urn:ietf:rfc:3986", "value": f"urn:uuid:{uuid5(NAMESPACE_URL, key)}"}
    insurer = {"resourceType": "Organization", "id": "insurer", "name": payer_name}
    coverage = {
        "resourceType": "Coverage",
        "id": "coverage",
        "status": "draft",
        "beneficiary": {"reference": reference_of(patient)},
        "payor": [{"reference": "Organization/insurer"}],
    }
    in_india = request.lob is LineOfBusiness.PUBLIC
    # Codes from the American standard for claims mean nothing to PM-JAY.
    american = {
        "extension": [
            _coded_extension("serviceItemRequestType", "1525", "HS", "Health Services Review"),
            _coded_extension("certificationType", "1322", "I", "Initial"),
        ]
    }
    item = {
        **({} if in_india else american),
        "sequence": 1,
        "productOrService": {
            "coding": [{"system": code.system.uri, "code": code.code}],
            "text": request.procedure,
        },
        "servicedDate": request.date_of_service.isoformat(),
    }
    if diagnoses:
        item["diagnosisSequence"] = list(range(1, len(diagnoses) + 1))
    if site in _PLACES:
        place = {"system": _PLACE_OF_SERVICE, "code": _PLACES[site]}
        item["locationCodeableConcept"] = {"coding": [place]}
    claim = {
        "resourceType": "Claim",
        "id": "request",
        "identifier": [identifier],
        "status": "draft",  # PAS requires `active`, which a person sets when submitting
        "type": _concept("claim-type", "institutional" if in_india else "professional"),
        "use": "preauthorization",
        "patient": {"reference": reference_of(patient)},
        "created": created.isoformat(timespec="seconds"),
        "insurer": {"reference": "Organization/insurer"},
        "provider": {"display": "To be completed by staff"},
        "priority": _concept("processpriority", "normal"),
        "diagnosis": [
            {
                "sequence": number,
                "diagnosisCodeableConcept": {
                    "coding": [{"system": _ICD10, "code": diagnosis.code}],
                    "text": diagnosis.name,
                },
            }
            for number, diagnosis in enumerate(diagnoses, 1)
        ],
        "supportingInfo": [
            {
                "sequence": number,
                "category": _concept("claiminformationcategory", "info")
                if in_india
                else {
                    "coding": [
                        {
                            "system": f"{_PAS}/CodeSystem/PASTempCodes",
                            "code": "additionalInformation",
                        }
                    ]
                },
                "valueReference": {"reference": reference_of(resource)},
            }
            for number, resource in enumerate(evidence, 1)
        ],
        "insurance": [
            {"sequence": 1, "focal": True, "coverage": {"reference": "Coverage/coverage"}}
        ],
        "item": [item],
    }
    claim = {name: value for name, value in claim.items() if value != []}
    return {
        "resourceType": "Bundle",
        "identifier": identifier,
        "type": "collection",
        "timestamp": created.isoformat(timespec="seconds"),
        "entry": [
            {"fullUrl": f"http://authpilot.local/fhir/{reference_of(r)}", "resource": r}
            for r in (claim, patient, insurer, coverage, *evidence)
        ],
    }


def _concept(system: str, code: str) -> dict:
    return {"coding": [{"system": f"{_TERMINOLOGY}/{system}", "code": code}]}


def _coded_extension(name: str, x12_element: str, code: str, display: str) -> dict:
    coding = {"system": f"{_X12}/{x12_element}", "code": code, "display": display}
    return {
        "url": f"{_PAS}/StructureDefinition/extension-{name}",
        "valueCodeableConcept": {"coding": [coding]},
    }


def _packet(
    check: CheckResult,
    record: PatientRecord,
    code: CodeInfo,
    payer_name: str,
    diagnoses: Sequence[Diagnosis],
    to_complete: Sequence[str],
) -> str:
    request, on = check.request, check.request.date_of_service
    described = {entry.reference: entry.text for entry in record.entries(on)}
    codes = ", ".join(f"{d.name} ({d.code})" for d in diagnoses) or "to be completed"
    lines = [
        f"# Prior authorization request: {request.procedure}",
        "",
        "**Draft, not submitted.** Check every line, complete the open items and submit it "
        "yourself. AuthPilot does not decide whether a request is approved.",
        "",
        f"- Patient: #{request.patient_id}, {record.describe_patient(on)}",
        f"- Payer: {payer_name}",
        f"- Service: {request.procedure}, {code.system} {code.code}"
        + (f" ({code.name})" if code.name and code.system == "HCPCS" else ""),
        f"- Date of service: {on.isoformat()}",
        f"- Diagnosis: {codes}",
        "",
        "## Is authorization required?",
        "",
        f"**{_requirement(check)}** {check.requirement.rationale}",
        *(f"- {_cite(citation)}" for citation in check.requirement.citations),
        "",
        "## Clinical criteria",
        "",
    ]
    if not check.criteria:
        lines.append("No published criteria were found for this service. Check with the payer.")
    for number, item in enumerate(check.criteria, 1):
        quote = item.criterion.replace("\n", "\n   > ")
        lines += [f"{number}. {_VERDICTS[item.verdict]}: {item.rationale}", "", f"   > {quote}", ""]
        lines += [f"   - Policy: {_cite(citation)}" for citation in item.citations]
        lines += [f"   - Chart: {described[r]} `{r}`" for r in item.evidence if r in described]
        lines.append("")
    missing = [_one_line(c) for c in check.criteria if c.verdict is Verdict.MISSING_EVIDENCE]
    if missing:
        lines += ["## Missing documents", ""]
        lines += [f"- [ ] Documentation that shows: {text}" for text in missing] + [""]
    lines += ["## To complete before submitting", ""]
    lines += [f"- [ ] {text}" for text in to_complete] + [""]
    if check.warnings:
        lines += ["## Points to check", ""] + [f"- {text}" for text in check.warnings] + [""]
    return "\n".join(lines)


def _requirement(check: CheckResult) -> str:
    return {
        RequirementStatus.REQUIRED: "Yes.",
        RequirementStatus.CONDITIONAL: "It depends.",
        RequirementStatus.NOT_REQUIRED: "No.",
        RequirementStatus.NOT_FOUND: "Not settled.",
    }[check.requirement.status]


def _cite(citation: PolicyCitation) -> str:
    return (
        f"{citation.title}, version {citation.version}, {citation.locator} <{citation.source_url}>"
    )


def _one_line(item: CriterionResult) -> str:
    """The whole criterion, because "One of the following:" alone asks staff for nothing."""
    text = " ".join(line.strip().removeprefix("- ") for line in item.criterion.split("\n"))
    return re.sub(r"[ ;,]*(?:\band)?[ ;,]*$", "", text)
