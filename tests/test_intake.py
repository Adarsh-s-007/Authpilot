from datetime import date

import pytest
from conftest import ScriptedModel

from authpilot.agent.intake import read_request
from authpilot.config import get_settings
from authpilot.payers import PayerDirectory

TODAY = date(2026, 12, 22)
NOTHING = {"procedure": "", "site_of_service": "", "state": "", "date_of_service": ""}


@pytest.fixture(scope="module")
def payers():
    return PayerDirectory.load(get_settings().payers_path)


def read(text, payers, **parts):
    model = ScriptedModel(RequestParts={**NOTHING, **parts})
    return read_request(text, text, payers, model, TODAY)


def test_the_demo_sentence(payers):
    text = "Lumbar spine MRI (CPT 72148) for patient #1042, payer: UnitedHealthcare."
    found = read(text, payers, procedure="Lumbar spine MRI")
    request = found.request
    assert (request.payer, request.lob) == ("uhc", "commercial")
    assert (request.code, request.patient_id) == ("72148", "1042")
    assert request.date_of_service == TODAY
    assert found.warnings == [
        "The date of service was not given. Policies in force on 2026-12-22 were used."
    ]


def test_a_code_in_lowercase_is_a_code(payers):
    text = "cpap for sleep apnea, hcpcs e0601, patient 1207, original medicare"
    assert read(text, payers, procedure="cpap").request.code == "E0601"


def test_details_come_only_from_the_text(payers):
    text = "UHC, pt 1042: knee surgery (29881) in Ohio on 01/15/2027"
    given = {"procedure": "knee surgery", "state": "Ohio", "date_of_service": "01/15/2027"}
    found = read(text, payers, **given, site_of_service="outpatient hospital")
    assert found.request.date_of_service == date(2027, 1, 15)
    assert found.request.state == "Ohio"
    assert found.request.site_of_service is None
    assert found.warnings == []


def test_the_model_sees_only_the_cleaned_message_without_the_patient_number(payers):
    text = "UHC, lumbar MRI 72148 for Ann Lee, patient #1042"
    model = ScriptedModel(RequestParts={**NOTHING, "procedure": "MRI for Ann Lee"})
    found = read_request(text, text.replace("Ann Lee", "<NAME>"), payers, model, TODAY)
    [(_, prompt)] = model.calls
    assert "for <NAME>, patient #<PATIENT>" in prompt
    assert found.request.patient_id == "1042"
    assert found.request.procedure == "Code 72148"


def test_a_five_digit_patient_number_is_not_a_code(payers):
    found = read("Medicare, patient #10421, CPAP E0601", payers, procedure="CPAP")
    assert (found.request.code, found.request.patient_id) == ("E0601", "10421")


@pytest.mark.parametrize(
    ("text", "question"),
    [
        ("Lumbar MRI 72148 for patient #1042", "Which payer is it?"),
        ("Lumbar MRI 72148, payer: Medicare Advantage", "no policies for Medicare Advantage"),
        ("UHC or Medicare, 72148", "more than one payer"),
        ("UHC, 72148 and 72141", "Which code: 72148, 72141?"),
        ("UHC, 72148 for patient #1 and patient #2", "Which patient: 1, 2?"),
        ("UHC, please check", "Which procedure is it?"),
    ],
)
def test_it_asks_instead_of_guessing(payers, text, question):
    found = read(text, payers)
    assert found.request is None
    assert question in found.question
