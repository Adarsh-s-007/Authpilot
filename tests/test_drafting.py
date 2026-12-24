from datetime import UTC, date, datetime

import pytest
from conftest import CHART, make_policy

from authpilot.codes import CodeInfo
from authpilot.drafting import draft_request
from authpilot.fhir.record import PatientRecord
from authpilot.fhir.scenarios import build_bundle
from authpilot.ingest.chunk import chunk_pages
from authpilot.schemas import (
    CheckResult,
    CriterionResult,
    Page,
    PARequest,
    PolicyCitation,
    RequirementAnswer,
)

[POLICY] = chunk_pages(make_policy(), [Page(locator="p. 2", number=2, text="Rules")])
NOW = datetime(2026, 12, 22, 9, 30, tzinfo=UTC)


def record(**changes):
    resources = [e["resource"] for e in build_bundle("1042", {**CHART, **changes})["entry"]]
    patient = next(r for r in resources if r["resourceType"] == "Patient")
    return PatientRecord(patient, [r for r in resources if r is not patient]).as_of(NOW.date())


def criterion(text, verdict, *evidence):
    return CriterionResult(
        criterion=text,
        verdict=verdict,
        rationale="Because.",
        citations=[PolicyCitation.of(POLICY)],
        evidence=list(evidence),
    )


def draft(*criteria, chart=None, site=None, status="required", warnings=()):
    check = CheckResult(
        request=PARequest(
            payer="uhc",
            lob="commercial",
            code="72148",
            procedure="Lumbar MRI",
            date_of_service=date(2026, 12, 22),
            patient_id="1042",
        ),
        requirement=RequirementAnswer(status=status, rationale="The list says so.", citations=[]),
        criteria=list(criteria),
        retrieved=[],
        facts=[],
        warnings=list(warnings),
        model="fake",
        input_tokens=0,
        output_tokens=0,
    )
    code = CodeInfo(code="72148", system="CPT", name="lumbar MRI")
    return draft_request(check, chart or record(), code, "UHC", site, NOW)


def claim(result):
    return result.bundle["entry"][0]["resource"]


def test_verdicts_are_sorted_into_what_staff_must_do():
    result = draft(
        criterion("Six weeks of therapy", "met", "Procedure/1042-pt"),
        criterion("BMI over 40", "not_met", "Observation/1042-bmi"),
        criterion("One of the following:\n  - X-ray; or\n  - CT; and", "missing_evidence"),
        warnings=["The date was assumed."],
    )
    assert result.missing_documents == [
        "Documentation that shows: One of the following: X-ray; or CT"
    ]
    assert result.not_met == ["BMI over 40"]
    for text in (
        "2. **Not met**: Because.",
        "   >   - X-ray; or",
        "PA list, version v2, p. 2 <https://payer.example/list.pdf>",
        "`Procedure/1042-pt`",
        "- The date was assumed.",
        "- [ ] Member ID and plan",
    ):
        assert text in result.packet


def test_the_claim_is_a_draft_with_only_the_cited_evidence():
    result = draft(criterion("Six weeks of therapy", "met", "Procedure/1042-pt"))
    drafted = claim(result)
    assert (drafted["status"], drafted["use"]) == ("draft", "preauthorization")
    assert "profile" not in drafted.get("meta", {})
    assert [info["valueReference"]["reference"] for info in drafted["supportingInfo"]] == [
        "Procedure/1042-pt"
    ]
    kinds = [entry["resource"]["resourceType"] for entry in result.bundle["entry"]]
    assert kinds == ["Claim", "Patient", "Organization", "Coverage", "Procedure"]
    [item] = drafted["item"]
    assert item["productOrService"]["coding"][0]["code"] == "72148"
    # The AMA owns the official description, so none is filled in.
    assert "display" not in item["productOrService"]["coding"][0]


def test_the_same_request_keeps_its_identifier():
    first, second = draft(), draft(criterion("X", "missing_evidence"))
    assert claim(first)["identifier"] == claim(second)["identifier"]


@pytest.mark.parametrize(
    ("site", "place"),
    [("home", "12"), ("office", "11"), ("outpatient hospital", None), (None, None)],
)
def test_the_place_of_service_is_filled_in_only_if_it_is_certain(site, place):
    result = draft(site=site)
    [item] = claim(result)["item"]
    coded = item.get("locationCodeableConcept", {"coding": [{}]})["coding"][0].get("code")
    assert coded == place
    assert ("Place of service" in result.to_complete) == (place is None)


def test_a_missing_diagnosis_is_left_to_staff():
    result = draft(chart=record(conditions={}))
    assert "diagnosis" not in claim(result)
    assert "diagnosisSequence" not in claim(result)["item"][0]
    assert any(text.startswith("Diagnosis") for text in result.to_complete)
    assert "- Diagnosis: to be completed" in result.packet


def test_no_published_criteria_is_said_plainly():
    assert "No published criteria were found" in draft().packet
    assert "**It depends.**" in draft(status="conditional").packet
