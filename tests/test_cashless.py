"""The cashless form of the insurers in India, with made-up patients and a scripted model."""

import asyncio
import dataclasses
import json
import re
from datetime import date
from pathlib import Path

import pytest
from conftest import FakeModel, ScriptedModel
from fastapi.testclient import TestClient
from pydantic import ValidationError
from typer.testing import CliRunner

from authpilot import cli, services
from authpilot.agent.form import MOST_ENTRIES, pick_entries
from authpilot.agent.prompts import form_entries_schema, form_reason_schema
from authpilot.api import create_app
from authpilot.cashless import (
    CashlessDesk,
    FormSpec,
    Picked,
    fill_form,
    is_surgery,
    without_sensitive,
)
from authpilot.config import get_settings
from authpilot.evals.cashless import load_cashless_cases, score
from authpilot.fhir.record import BundleRecordSource, PatientRecord
from authpilot.fhir.scenarios import build_bundle, write_patient_bundles
from authpilot.ops.audit import AuditLog
from authpilot.ops.database import open_database
from authpilot.payers import PayerDirectory
from authpilot.schemas import LineOfBusiness, PARequest

GOLDEN = Path("evals/golden")
SENTENCE = "Laparoscopic cholecystectomy for patient #2026 on 22/12/2026, payer: Star Health"
CHART = {
    "gender": "female",
    "born": date(1971, 4, 18),
    "state": "Telangana",
    "country": "IN",
    "conditions": {
        "dm": {"text": "Type 2 diabetes", "icd10": "E11.9", "onset": "2014-06-10"},
        "stones": {"text": "Gallstones", "icd10": "K80.20", "onset": "2026-10-05"},
        "hiv": {"text": "HIV infection", "icd10": "B20", "onset": "2016-09-01"},
    },
    "procedures": {
        "visit": {"text": "Consultation", "date": "2026-10-07", "note": "Asha Rao has pain."},
        "clinic": {"text": "Clinic visit", "date": "2026-10-09", "note": "CD4 count 640."},
        "usg": {"text": "USG of the abdomen", "date": "2026-10-08", "note": "Several stones."},
        "old": {"text": "Drainage", "date": "2019-01-02"},
    },
}


def make_bundle(chart=CHART):
    bundle = build_bundle("2026", chart)
    bundle["entry"][0]["resource"] |= {
        "name": [{"family": "Rao", "given": ["Asha"]}],
        "telecom": [{"system": "phone", "value": "00000 12345"}],
        "address": [{"line": ["1 Test Road"], "city": "Hyderabad", "state": "Telangana"}],
    }
    return bundle


def record(chart=CHART):
    patient, *resources = (entry["resource"] for entry in make_bundle(chart)["entry"])
    return PatientRecord(patient, resources)


@pytest.fixture(scope="module")
def spec():
    return FormSpec.load(get_settings().cashless_path)


def pick(**changes):
    request = PARequest(
        payer="star-health",
        lob=LineOfBusiness.PRIVATE,
        procedure=changes.pop("procedure", "Laparoscopic cholecystectomy"),
        date_of_service=date(2026, 12, 22),
        patient_id="2026",
    )
    entries = {
        "reason": ["Condition/2026-stones"],
        "complaint": ["Procedure/2026-visit"],
        "findings": ["Procedure/2026-usg"],
        "earlier": ["Procedure/2026-old"],
    }
    return Picked(
        **{"request": request, "insurer": "Star Health", "admission": request.date_of_service}
        | entries
        | changes
    )


def values_of(form):
    return {field.id: field.value for field in form.fields}


def test_code_fills_the_form_from_the_chart(spec):
    form = fill_form(spec, pick(), record())
    values = values_of(form)
    expected = {
        "insurer": "Star Health",
        "name": "Asha Rao",
        "gender": "Female",
        "age": "55 years 8 months",
        "born": "18/04/1971",
        "phone": "00000 12345",
        "address": "1 Test Road, Hyderabad, Telangana",
        "complaint": "Gallstones\n07/10/2026 Consultation: Asha Rao has pain.",
        "findings": "08/10/2026 USG of the abdomen: Several stones.",
        "duration": "78",
        "first_visit": "07/10/2026",
        "history": "02/01/2019 Drainage",
        "diagnosis": "Gallstones",
        "icd10": "K80.20",
        "treatment": "Surgical",
        "surgery": "Laparoscopic cholecystectomy",
        "admission": "22/12/2026",
        "diabetes": "Yes, since 06/2014: Type 2 diabetes",
    }
    assert {name: value for name, value in values.items() if value} == expected
    assert "USG of the abdomen, 08/10/2026" in form.to_attach
    source = next(field.source for field in form.fields if field.id == "icd10")
    assert source == "Chart: Gallstones, 05/10/2026"


def test_entries_that_the_model_did_not_name_are_listed(spec):
    form = fill_form(spec, pick(findings=[]), record())
    # Neither the clinic visit about HIV nor the conditions, which are on the form anyway.
    assert form.left_out == ["USG of the abdomen, 08/10/2026"]
    assert "USG" not in form.to_text()
    visits = {f"v{n}": {"text": "Visit", "date": f"{2000 + n}-01-01"} for n in range(20)}
    listed = fill_form(spec, pick(), record(CHART | {"procedures": visits})).left_out
    assert (listed[0], listed[-1]) == ("Visit, 01/01/2019", "8 older entries")


def test_a_treatment_over_weeks_shows_both_days(spec):
    physio = {"text": "Physiotherapy", "from": "2026-06-01", "to": "2026-08-31", "note": "No help."}
    chart = CHART | {"procedures": {"old": physio}}
    values = values_of(fill_form(spec, pick(), record(chart)))
    assert values["history"] == "01/06/2026 to 31/08/2026 Physiotherapy: No help."


def test_what_the_chart_does_not_say_stays_open_and_is_never_a_no(spec):
    form = fill_form(spec, pick(), record())
    values, still_open = values_of(form), {field.id for field in form.open}
    assert {"heart", "cancer", "hiv", "doctor", "policy", "total"} <= still_open
    assert "No" not in values.values()
    assert values["pcs"] == ""
    # The fields on accidents and births do not count, because nothing says that there was one.
    assert not {"road_accident", "delivery"} & still_open


def test_hiv_reaches_neither_the_model_nor_the_form(spec):
    # Even if a list names the entry.
    form = fill_form(spec, pick(complaint=["Procedure/2026-clinic"]), record())
    assert not re.search(r"CD4|infection|B20", form.to_text())
    left = without_sensitive(record()).references
    assert not {"Condition/2026-hiv", "Procedure/2026-clinic"} & left
    assert "Condition/2026-dm" in left


@pytest.mark.parametrize(
    ("text", "hidden"),
    [
        ("hiv positive", True),
        ("PLHIV on treatment", True),
        ("Retroviral disease", True),
        ("Dolutegravir 50 mg daily", True),
        ("VDRL reactive", True),
        ("Wears hearing aids", False),
        ("Hepatitis B", False),
    ],
)
def test_other_words_for_it_are_found_too(text, hidden):
    chart = CHART | {"conditions": {"it": {"text": text, "onset": "2020-01-01"}}}
    left = without_sensitive(record(chart)).references
    assert ("Condition/2026-it" not in left) == hidden


@pytest.mark.parametrize(
    ("illness", "field"),
    [
        ({"text": "Prediabetes"}, "other_illness"),
        ({"text": "Diabetes mellitus"}, "diabetes"),
        ({"text": "High blood pressure", "icd10": "I10"}, "hypertension"),
        ({"text": "Pulmonary hypertension"}, "other_illness"),
        ({"text": "Heart failure", "icd10": "I50.9"}, "heart"),
        ({"text": "Acute bronchitis"}, "other_illness"),
        ({"text": "COPD"}, "lungs"),
        ({"text": "Breast cancer", "icd10": "C50.9", "status": "remission"}, "cancer"),
        ({"text": "Suspected lung cancer"}, None),
        ({"text": "Full-time employment (finding)"}, None),
        ({"text": "Hypothyroidism", "icd10": "E03.9"}, "other_illness"),
        ({"text": "Sprained ankle", "status": "resolved"}, None),
    ],
)
def test_each_past_illness_is_on_its_own_line(spec, illness, field):
    chart = CHART | {"conditions": {"it": {"onset": "2020-05-01", **illness}}}
    values = values_of(fill_form(spec, pick(reason=[]), record(chart)))
    asked = [f.id for s in spec.sections if s.title.startswith("Past") for f in s.fields]
    ended = " (in the past)" if illness.get("status") == "remission" else ""
    expected = {field: f"Yes, since 05/2020: {illness['text']}{ended}"} if field else {}
    assert {name: values[name] for name in asked if values[name]} == expected


@pytest.mark.parametrize(
    ("procedure", "expected"),
    [
        ("Total knee replacement", True),
        ("Total replacement of the right knee", True),
        ("Caesarean section", True),
        ("PCNL", True),
        ("Admission for dengue fever", False),
        ("Hormone replacement therapy", False),
        ("Non-surgical treatment of a fracture", False),
    ],
)
def test_only_an_operation_is_ticked_as_surgical(spec, procedure, expected):
    assert is_surgery(procedure) == expected
    values = values_of(fill_form(spec, pick(procedure=procedure), record()))
    assert (values["treatment"], values["surgery"], values["medical"]) == (
        ("Surgical", procedure, "") if expected else ("", "", procedure)
    )


def test_code_sorts_the_entries_that_the_model_names():
    chart = without_sensitive(record()).entries(date(2026, 12, 22))
    model = ScriptedModel(
        FormReason={"reason": "condition-2"},
        FormEntries={"entries": ["procedure-1", "procedure-2", "procedure-3"]},
    )
    picked, notes, _ = pick_entries(model, "Cholecystectomy", chart)
    assert picked == {
        "reason": ["Condition/2026-stones"],
        "earlier": ["Procedure/2026-old"],
        "complaint": ["Procedure/2026-visit"],
        "findings": ["Procedure/2026-usg"],
    }
    assert notes == []
    assert "<illness>Gallstones</illness>" in model.calls[1][1]


def test_an_entry_named_only_by_its_code_works_too():
    chart = without_sensitive(record()).entries(date(2026, 12, 22))
    chart = [dataclasses.replace(entry, name="") for entry in chart]
    model = ScriptedModel(
        FormReason={"reason": "condition-2"}, FormEntries={"entries": ["procedure-2"]}
    )
    picked, _, _ = pick_entries(model, "Cholecystectomy", chart)
    assert picked["complaint"] == ["Procedure/2026-visit"]
    assert "Gallstones" in model.calls[1][1].split("<illness>")[1]


def test_the_questions_are_the_same_on_another_day():
    asked = []
    for day in (date(2026, 12, 22), date(2026, 12, 30)):
        model = ScriptedModel(FormReason={"reason": "condition-2"}, FormEntries={"entries": []})
        pick_entries(model, "Cholecystectomy", without_sensitive(record()).entries(day))
        asked.append([prompt for _, prompt in model.calls])
    assert asked[0] == asked[1]
    assert "[procedure-2] 2026-10-07. Procedure or visit: Consultation" in asked[0][1]


def test_the_model_can_only_name_entries_of_the_chart():
    schema = form_entries_schema(["procedure-1", "observation-1"])
    with pytest.raises(ValidationError):
        schema.model_validate({"entries": ["procedure-2"]})
    with pytest.raises(ValidationError):
        form_reason_schema(["condition-1"]).model_validate({"reason": "Diabetes"})


def test_a_long_chart_is_cut_to_the_newest_entries():
    visits = {f"v{n}": {"text": "Visit", "date": f"{1940 + n}-01-01"} for n in range(80)}
    chart = record(CHART | {"procedures": visits}).entries(date(2026, 12, 22))
    model = ScriptedModel(FormReason={"reason": "none"}, FormEntries={"entries": []})
    picked, notes, _ = pick_entries(model, "Appendectomy", chart)
    assert model.calls[1][1].count("[procedure-") == MOST_ENTRIES
    assert "[procedure-80]" in model.calls[1][1]
    assert not any(picked.values())
    assert [note.split()[0] for note in notes] == ["No", "Only"]


def scripted():
    parts = {"procedure": "Laparoscopic cholecystectomy", "site_of_service": "", "state": ""}
    return ScriptedModel(
        RequestParts=lambda text: (
            parts | {"date_of_service": "22/12/2026" if "22/12/2026" in text else ""}
        ),
        FormReason={"reason": "condition-2"},
        FormEntries={"entries": ["procedure-2", "procedure-3"]},
    )


@pytest.fixture
def charts(tmp_path):
    (tmp_path / "asha.json").write_text(json.dumps(make_bundle()), "utf-8")
    return BundleRecordSource(tmp_path)


def test_the_agent_picks_entries_and_the_model_sees_no_name(make_agent, charts):
    model = scripted()
    agent = make_agent(model)
    result = asyncio.run(agent.run(SENTENCE))
    assert (result.check, result.draft, result.question) == (None, None, None)
    assert result.picked.reason == ["Condition/2026-stones"]
    assert result.picked.admission == date(2026, 12, 22)
    assert any("does not know the rules of Star Health" in w for w in result.picked.warnings)
    seen = " ".join(prompt for _, prompt in model.calls)
    assert "Gallstones" in seen
    assert not re.search(r"Asha|Rao|12345|Test Road|HIV|CD4", seen)


def test_what_is_missing_from_the_sentence(make_agent, charts):
    agent = make_agent(scripted())
    asked = asyncio.run(agent.run("Laparoscopic cholecystectomy, payer: Star Health"))
    assert "Which patient is it?" in asked.question
    undated = asyncio.run(agent.run(SENTENCE.replace(" on 22/12/2026", ""))).picked
    assert undated.admission is None
    assert any("date of admission was not given" in text for text in undated.warnings)


def test_the_api_adds_the_name_last_and_logs_no_content(make_rag, make_agent, charts, spec):
    database = open_database("sqlite://")
    app = create_app(
        make_rag(FakeModel(), charts), make_agent(scripted()), database, CashlessDesk(charts, spec)
    )
    with TestClient(app) as http:
        body = http.post("/v1/requests", json={"text": SENTENCE}).json()
        plans = {plan["payer"]: plan for plan in http.get("/v1/payers").json()}
        form = {"payer": "star-health", "lob": "private", "procedure": "Cholecystectomy"}
        form |= {"date_of_service": "2026-12-22", "patient_id": "2026"}
        assert http.post("/v1/check", json=form).status_code == 422
        assert http.post("/v1/requests", json=form).json()["cashless"]["insurer"] == "Star Health"
    assert "picked" not in body
    values = {f["id"]: f["value"] for s in body["cashless"]["sections"] for f in s["fields"]}
    assert (values["name"], values["duration"]) == ("Asha Rao", "78")
    assert plans["star-health"]["lob"] == "private"
    *_, logged = AuditLog(database).find()
    assert (logged["outcome"], logged["patient_id"], logged["payer"]) == (
        "form",
        "2026",
        "star-health",
    )
    assert "Asha" not in str(logged)


def test_the_command_line_saves_the_form(make_agent, charts, spec, tmp_path, monkeypatch):
    monkeypatch.setattr(services, "build_agent", lambda _: make_agent(scripted()))
    monkeypatch.setattr(services, "build_desk", lambda _: CashlessDesk(charts, spec))
    result = CliRunner().invoke(cli.app, ["request", SENTENCE, "--output", str(tmp_path / "out")])
    assert result.exit_code == 0
    text = (tmp_path / "out" / "cashless-form.md").read_text("utf-8")
    assert "- F. Provisional diagnosis: Gallstones" in text
    assert "- D.ii. Heart disease: ______" in text
    # A second line stays in its item of the list.
    assert "Gallstones\n  07/10/2026 Consultation" in text
    assert "Nothing was submitted" in result.output


@pytest.mark.parametrize(
    ("text", "name"),
    [
        ("payer: Star Health", "Star Health"),
        ("policy of Manipal Cigna", "ManipalCigna"),
        ("payer: Cigna", "Cigna commercial"),
        ("Bajaj Allianz", "Bajaj General"),
        ("insurer HDFC ergo", "HDFC ERGO"),
    ],
)
def test_the_longest_name_is_the_insurer(text, name):
    assert PayerDirectory.load(get_settings().payers_path).find(text).name == name


def test_the_expected_forms_fit_the_made_up_patients(tmp_path, spec):
    """With the expected entries, code alone gives every expected field and leaks nothing."""
    write_patient_bundles(GOLDEN / "patients.yaml", tmp_path)
    desk = CashlessDesk(BundleRecordSource(tmp_path), spec)
    for case in load_cashless_cases(GOLDEN / "cashless.yaml"):
        references = desk.records.get(case.patient).as_of(case.request.date_of_service).references
        lists = {n: getattr(case, n) for n in ("reason", "complaint", "findings", "earlier")}
        assert {r for refs in lists.values() for r in refs} | set(case.either) <= references
        picked = Picked(
            request=case.request,
            insurer="Star Health",
            admission=case.request.date_of_service,
            **lists,
        )
        result = score(case, picked, desk.fill(picked))
        assert result["is_right"], result
