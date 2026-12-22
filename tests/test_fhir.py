import json
from datetime import date

import httpx
import pytest

from authpilot.fhir.record import BundleRecordSource, HapiRecordSource, PatientNotFoundError
from authpilot.fhir.scenarios import build_bundle

SPEC = {
    "gender": "female",
    "born": date(1979, 12, 23),
    "state": "OH",
    "conditions": {"lbp": {"text": "Low back pain", "icd10": "M54.50", "onset": "2026-10-01"}},
    "procedures": {
        "pt": {
            "text": "Physical therapy",
            "from": "2026-10-05",
            "to": "2026-11-20",
            "note": "Done.",
        },
        "later": {"text": "Follow-up visit", "date": "2027-01-05"},
    },
    "observations": {
        "bmi": {"text": "BMI", "date": "2026-12-01", "value": 31.2, "unit": "kg/m2"},
        "motor": {"text": "Strength", "date": "2026-12-01", "value": "5 of 5"},
    },
}


@pytest.fixture
def source(tmp_path):
    (tmp_path / "patient.json").write_text(json.dumps(build_bundle("1042", SPEC)), "utf-8")
    return BundleRecordSource(tmp_path)


@pytest.mark.parametrize("key", ["1042", "#1042", "pt-1042"])
def test_patient_is_found_by_number_or_id(source, key):
    assert source.get(key).patient["id"] == "pt-1042"


def test_unknown_patient(source):
    with pytest.raises(PatientNotFoundError):
        source.get("9999")


def test_prompt_has_a_citable_line_for_each_entry(source):
    lines = source.get("1042").to_prompt(date(2026, 12, 22)).splitlines()
    assert lines[0] == "[Patient/pt-1042] age 46, female, state OH"
    assert "[Condition/1042-lbp] Low back pain (M54.50); 2026-10-01; active" in lines
    assert (
        "[Procedure/1042-pt] Physical therapy; 2026-10-05 to 2026-11-20; completed; Done." in lines
    )
    assert "[Observation/1042-bmi] BMI; 31.2 kg/m2; 2026-12-01; final" in lines
    assert "[Observation/1042-motor] Strength; 5 of 5; 2026-12-01; final" in lines


def test_entries_after_the_date_of_service_are_hidden(source):
    references = source.get("1042").as_of(date(2026, 12, 22)).references
    assert "Procedure/1042-pt" in references
    assert "Procedure/1042-later" not in references


def test_server_reader_looks_up_the_number_and_follows_pages():
    resources = [entry["resource"] for entry in build_bundle("1042", SPEC)["entry"]]
    by_type = {}
    for resource in resources:
        by_type.setdefault(resource["resourceType"], []).append(resource)
    requests = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(str(request.url))
        kind = request.url.path.rsplit("/", 1)[-1]
        found = by_type.get(kind, [])
        if kind == "Patient" and request.url.params.get("identifier") != "1042":
            found = []
        links = []
        if kind == "Observation" and "page" not in request.url.params:
            links = [{"relation": "next", "url": "http://fhir.test/fhir/Observation?page=2"}]
            found = found[:1]
        elif kind == "Observation":
            found = found[1:]
        return httpx.Response(200, json={"entry": [{"resource": r} for r in found], "link": links})

    client = httpx.Client(transport=httpx.MockTransport(respond))
    record = HapiRecordSource("http://fhir.test/fhir/", client).get("#1042")

    assert record.references == {f"{r['resourceType']}/{r['id']}" for r in resources}
    assert "http://fhir.test/fhir/Condition?patient=pt-1042&_count=200" in requests
