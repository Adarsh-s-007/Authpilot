"""What identifies a patient must not reach a model, and the evidence must stay."""

import pytest

from authpilot.fhir.record import PatientNotFoundError, PatientRecord
from authpilot.guardrails.redaction import RedactedRecords, Redactor

redact = Redactor()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Seen by Dr. Maria O'Brien. Pain 7/10.", "Seen by Dr. <NAME>. Pain 7/10."),
        ("Her daughter Priya drives her.", "Her daughter <NAME> drives her."),
        ("Referred by Óscar McClure.", "Referred by <NAME>."),
        ("Jane Smith-Jones, PT signed it.", "<NAME>, PT signed it."),
        ("Call 614-555-0137 or a.lee@example.org.", "Call <PHONE> or <EMAIL>."),
        ("Lives at 29 NORTH ADAMS STREET, AKRON, OH 44304.", "Lives at <ADDRESS>, OH <ADDRESS>."),
        ("Home visit at 746 O'Connell Orchard.", "Home visit at <ADDRESS>."),
        ("DOB 04/11/1979, MRN 00482913.", "DOB <BIRTH DATE>, MRN <ID>."),
        ("SSN 219-09-9999.", "SSN <SSN>."),
    ],
)
def test_identifiers_are_replaced_by_their_kind(text, expected):
    assert redact(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Completed 6 weeks of supervised physical therapy from 2026-08-03 to 2026-09-14.",
        "Positive straight leg raise on the left. L5-S1 radiculopathy (M54.17), 5/5 strength.",
        "Failed Levetiracetam and Lamotrigine. J44.9, N39.41.",
        "Patient Health Questionnaire 9 item (PHQ-9) total score 14.",
        "Patient reports pain of 7/10. Patient: age 47, female, state OH",
        "Completed Supervised PT. 6 Visits With Dr. orders. Patient Failed Gabapentin.",
        "Urea Nitrogen [Mass/volume] in Blood",
        "Aetna commercial, CPT 72148, outpatient hospital, date of service 2026-10-12",
    ],
)
def test_evidence_and_dates_stay(text):
    assert redact(text) == text


@pytest.mark.parametrize(
    ("text", "name"),
    [
        ("Maria Gonzalez watched the exercises.", "Maria Gonzalez"),
        ("Aetna commercial, 72148 lumbar MRI for John Smith in Ohio", "John Smith"),
        ("Óscar O'Brien drove the patient home.", "Óscar O'Brien"),
        ("Josh Bechtelar said that the pain is worse.", "Josh Bechtelar"),
        ("Maria said that the pain is worse.", "Maria"),
        ("Watson advised two weeks of rest.", "Watson"),
        ("Discussed the plan with Josh Bechtelar by phone.", "Josh Bechtelar"),
        ("Lives with Maria and two children.", "Maria"),
        ("The social worker Okonkwo-Eze called.", "Okonkwo-Eze"),
        ("According to Natarajan, sleep is better.", "Natarajan"),
        ("We learned that Osinski visited on Monday.", "Osinski"),
    ],
)
def test_names_that_the_census_lists_are_hidden_without_a_cue(text, name):
    assert redact(text) == text.replace(name, "<NAME>")


@pytest.mark.parametrize(
    ("text", "name"),
    [
        ("Nkosi mentioned that the patient sleeps better.", "Nkosi"),
        ("The consent form was given to Zeynep Demir yesterday.", "Zeynep Demir"),
    ],
)
def test_the_trained_model_hides_names_that_the_rules_miss(text, name):
    assert Redactor(name_finder=lambda text: [])(text) == text
    assert redact(text) == text.replace(name, "<NAME>")


def test_code_overrules_the_model_where_it_knows_better():
    words = ("Kellgren", "Hoffmann", "mirabegron", "22548", "Medicare")

    def takes_everything_for_a_name(text):
        return [(text.index(word), text.index(word) + len(word)) for word in words if word in text]

    careful = Redactor(name_finder=takes_everything_for_a_name)
    for text in (
        "Kellgren Lawrence grade 3 on both knees",
        "Hoffmann's sign on the left",
        "Started mirabegron in May",
        "22548 | Arthrodesis",
        "Medicare covers it",
    ):
        assert careful(text) == text


@pytest.mark.parametrize(
    "text",
    [
        "Beck Depression Inventory 24",
        "Kellgren Lawrence grade 3 on both knees",
        "Lawrence General Hospital",
        "Will Follow up in May. Grant Approved.",
        "Naproxen helped. Reported that Gabapentin helped, too.",
        "Barrett's esophagus. Positive Hoffmann's sign. Grading of Manual Muscle Testing",
        "According to Medicare, seen in Virginia in August",
        "Failed Levetiracetam and Lamotrigine",
    ],
)
def test_medical_terms_that_look_like_names_stay(text):
    assert redact(text) == text


@pytest.mark.parametrize(
    ("text", "name"),
    [
        ("Aetna commercial, 72148 lumbar MRI for Josh Bechtelar in Ohio", "Josh Bechtelar"),
        ("Does Natarajan, Priya need approval for the MRI?", "Natarajan, Priya"),
        ("Priya's MRI, Aetna, in Ohio", "Priya's"),
        ("Maria needs a CPAP, Medicare", "Maria"),
    ],
)
def test_a_message_loses_more_names_than_a_chart(text, name):
    assert redact(text, find_names=True) == text.replace(name, "<NAME>")


@pytest.mark.parametrize(
    "text",
    [
        "Requesting Laparoscopic gastric bypass (CPT 43644) with UnitedHealthcare commercial",
        "Dear Original Medicare, does CPT 70551 Brain MRI need approval in Ohio?",
        "Will this need approval? Blue Cross, Virginia, on May 4",
    ],
)
def test_a_message_keeps_the_procedure_the_payer_and_the_state(text):
    assert redact(text, find_names=True) == text


def test_a_record_loses_who_the_patient_is_but_keeps_age_sex_and_state():
    patient = {
        "resourceType": "Patient",
        "id": "p1",
        "birthDate": "1979-04-11",
        "gender": "female",
        "name": [{"family": "Kling", "given": ["Clementine", "White"]}],
        "telecom": [{"value": "555-0100"}],
        "address": [{"line": ["1 A St"], "city": "Akron", "state": "OH"}],
    }
    note = "Clementine says it hurts. Her white cell count is normal. She lives at 1 A St."
    visit = {
        "resourceType": "Procedure",
        "id": "v1",
        "status": "completed",
        "code": {"text": "Kling exercise program"},
        "note": [{"text": note}],
    }

    class Source:
        def get(self, patient_id):
            return PatientRecord(patient, [visit])

    record = RedactedRecords(Source(), redact).get("p1")
    assert record.patient == {
        "resourceType": "Patient",
        "id": "p1",
        "birthDate": "1979-04-11",
        "gender": "female",
        "address": [{"state": "OH"}],
    }
    [cleaned] = record.resources
    said = cleaned["note"][0]["text"]
    assert said == "<NAME> says it hurts. Her white cell count is normal. She lives at <ADDRESS>."
    assert cleaned["code"]["text"] == "<NAME> exercise program"
    assert (cleaned["id"], cleaned["status"]) == ("v1", "completed")


def test_a_message_about_a_known_patient_loses_that_name():
    class Source:
        def get(self, patient_id):
            if patient_id != "7":
                raise PatientNotFoundError(patient_id)
            return PatientRecord({"name": [{"family": "Kling", "given": ["Alona"]}]}, [])

    records = RedactedRecords(Source(), redact)
    text = "UHC, lumbar MRI 72148 for Alona Kling, patient #7"
    assert records.clean(text, "7") == text.replace("Alona Kling", "<NAME>")
    assert "72148" in records.clean(text, "8")
