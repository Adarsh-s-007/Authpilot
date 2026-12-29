import re
from pathlib import Path

import pytest
from conftest import FakeModel, ScriptedModel
from fastapi.testclient import TestClient
from test_agent import SENTENCE, scripted

from authpilot.agent.intake import codes_in, patient_numbers
from authpilot.api import create_app
from authpilot.config import Settings, get_settings
from authpilot.fhir.record import BundleRecordSource
from authpilot.ops.access import AccessKeys, Budgets
from authpilot.ops.audit import AuditError, AuditLog
from authpilot.ops.database import metadata, open_database
from authpilot.payers import Payer, PayerDirectory
from authpilot.rag.llm import LLMOutputError, LLMUnavailableError
from authpilot.services import build_model

BODY = {
    "payer": "uhc",
    "lob": "commercial",
    "code": "72148",
    "procedure": "Lumbar MRI",
    "date_of_service": "2026-12-22",
}


@pytest.fixture
def database():
    return open_database("sqlite://")


@pytest.fixture
def client(make_rag, make_agent, tmp_path, database):
    def build(model=None):
        rag = make_rag(FakeModel(), BundleRecordSource(tmp_path))
        return TestClient(create_app(rag, make_agent(model or scripted()), database))

    return build


def test_health_reports_the_index_size(client):
    with client() as http:
        body = http.get("/health").json()
    assert body["status"] == "ok"
    assert body["chunks"] > 0


def test_check_returns_a_cited_answer(client):
    with client() as http:
        body = http.post("/v1/check", json={**BODY, "patient_id": "1042"}).json()
    assert body["requirement"]["status"] == "required"
    assert body["requirement"]["citations"][0]["version"] == "v2"
    assert [item["verdict"] for item in body["criteria"]] == ["met", "missing_evidence"]
    assert body["human_review_required"] is True


def test_a_sentence_becomes_a_draft_or_a_question(client):
    with client() as http:
        body = http.post("/v1/requests", json={"text": SENTENCE}).json()
        assert body["check"]["requirement"]["status"] == "required"
        assert "not submitted" in body["draft"]["packet"]
        body = http.post("/v1/requests", json={"text": "Lumbar MRI"}).json()
        assert "Which payer" in body["question"]


def test_a_form_becomes_a_draft_too(client):
    with client() as http:
        body = http.post("/v1/requests", json={**BODY, "patient_id": "1042"}).json()
    assert body["check"]["request"]["code"] == "72148"
    assert "not submitted" in body["draft"]["packet"]


def test_the_page_for_staff_loads_only_our_own_files(client):
    with client() as http:
        page = http.get("/")
        files = re.findall(r'(?:src|href)="([^"]+)"', page.text)
        assert files == ["/app.css", "/app.js", "/"]
        assert all(http.get(file).status_code == 200 for file in files)
        used = re.findall(r"url\(([^)]+)\)", http.get("/app.css").text)
        kinds = [http.get(file).headers["Content-Type"] for file in used]
        assert sorted(kinds) == ["font/woff2"] * 5 + ["image/webp"] * 2
        script = http.get("/app.js").text
        assert {"payer": "uhc", "lob": "commercial"}.items() <= http.get("/v1/payers").json()[
            0
        ].items()
    assert "script-src 'self'" in page.headers["Content-Security-Policy"]
    assert "font-src 'self'; img-src 'self'" in page.headers["Content-Security-Policy"]
    # Text from policies, charts and models must never be read as HTML.
    assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|eval\(", script)


def test_the_page_finds_its_fields_and_its_examples_are_complete(client):
    with client() as http:
        page, script = http.get("/").text, http.get("/app.js").text
    assert set(re.findall(r'\$\("([\w-]+)"\)', script)) <= set(re.findall(r'id="([\w-]+)"', page))

    examples = re.findall(r'^  \[".+", "(.+)"\],$', script, re.MULTILINE)
    payers = PayerDirectory.load(Path("configs/payers.yaml"))
    assert len(examples) == 6
    assert all(len(codes_in(text)) == 1 for text in examples)
    assert all(isinstance(payers.find(text), Payer) for text in examples)
    assert [len(patient_numbers(text)) for text in examples] == [1, 1, 1, 0, 1, 1]


def test_unknown_patient_is_404(client):
    with client() as http:
        for path in ("/v1/check", "/v1/search"):
            assert http.post(path, json={**BODY, "patient_id": "9"}).status_code == 404


def test_unknown_procedure_without_a_code_is_422(client):
    with client() as http:
        response = http.post("/v1/check", json={**BODY, "code": None, "procedure": "Mystery"})
    assert response.status_code == 422
    assert "Give the CPT or HCPCS code" in response.json()["detail"]


def test_without_a_model_lookups_work_and_criteria_are_503(client):
    with client(build_model(Settings(_env_file=None))) as http:
        assert http.post("/v1/search", json=BODY).status_code == 200
        # The list's rules are read by code, so this needs no model.
        assert http.post("/v1/check", json=BODY).json()["requirement"]["status"] == "required"
        response = http.post("/v1/check", json={**BODY, "patient_id": "1042"})
    assert response.status_code == 503
    assert "AUTHPILOT_LLM_BASE_URL" in response.json()["detail"]


@pytest.mark.parametrize(("error", "status"), [(LLMOutputError, 502), (LLMUnavailableError, 503)])
def test_a_model_failure_has_its_own_status(client, error, status):
    def fail(_):
        raise error("cut off")

    with client(ScriptedModel(Denials={"denials": []}, Labels=fail)) as http:
        response = http.post("/v1/check", json={**BODY, "patient_id": "1042"})
    assert response.status_code == status
    assert "cut off" in response.json()["detail"]


def test_every_request_is_logged_with_the_policy_versions_it_cites(client, database):
    log = AuditLog(database)
    key = AccessKeys(database).add("dana", "radiology")
    with client() as http:
        http.headers["Authorization"] = f"Bearer {key}"
        http.post("/v1/requests", json={"text": SENTENCE})
        http.post("/v1/requests", json={"text": "Lumbar MRI"})
        http.post("/v1/check", json={**BODY, "patient_id": "9"})
        http.post("/v1/search", json=BODY)
    search, missing, question, answer = log.find()
    assert {row["user"] for row in (search, missing, question, answer)} == {"dana"}
    assert (answer["patient_id"], answer["requirement"]) == ("1042", "required")
    assert [item["verdict"] for item in answer["criteria"]] == ["met", "missing_evidence"]
    assert {(c.about, c.version) for c in answer["cited"]} >= {("requirement", "v2")}
    assert question["outcome"] == "question"
    assert (missing["outcome"], missing["patient_id"]) == ("PatientNotFoundError", "9")
    assert {c.about for c in search["cited"]} == {"search"}


def test_an_answer_that_cannot_be_logged_is_not_given(client, database, monkeypatch):
    def fail(*_):
        raise AuditError("The audit log cannot be written, so no answer is given.")

    monkeypatch.setattr(AuditLog, "record", fail)
    with client() as http:
        response = http.post("/v1/check", json=BODY)
    assert response.status_code == 503
    assert "requirement" not in response.text


def test_callers_need_a_working_key_if_the_settings_say_so(client, database, monkeypatch):
    keys = AccessKeys(database)
    key = keys.add("dana", "radiology")
    with client() as http:
        assert http.post("/v1/check", json=BODY).status_code == 200
        wrong = {"Authorization": "Bearer ap-wrong"}
        assert http.post("/v1/check", json=BODY, headers=wrong).status_code == 401
    monkeypatch.setattr(get_settings(), "require_key", True)
    with client() as http:
        mine = {"Authorization": f"Bearer {key}"}
        assert http.post("/v1/check", json=BODY).status_code == 401
        assert http.post("/v1/check", json=BODY, headers=mine).status_code == 200
        assert http.get("/health").status_code == 200
        keys.block("dana")
        assert http.post("/v1/check", json=BODY, headers=mine).status_code == 401


def test_a_broken_database_is_a_503_and_not_a_crash(client, database):
    key = AccessKeys(database).add("dana", "radiology")
    with client() as http:
        metadata.drop_all(database)
        for headers in ({}, {"Authorization": f"Bearer {key}"}):
            response = http.post("/v1/check", json=BODY, headers=headers)
            assert response.status_code == 503
            assert "no answer is given" in response.json()["detail"]


def test_a_team_over_its_budget_waits_until_tomorrow(client, database):
    with client() as http:
        http.app.state.budgets = Budgets(teams={"none": 1})
        first = http.post("/v1/check", json={**BODY, "patient_id": "1042"})
        second = http.post("/v1/check", json=BODY)
        http.app.state.budgets = Budgets(teams={"radiology": 1})
        third = http.post("/v1/check", json=BODY)
    assert (first.status_code, second.status_code, third.status_code) == (200, 429, 200)
    assert "used its 1 model tokens" in second.json()["detail"]


def test_metrics_work_while_a_store_is_down(client, monkeypatch):
    def fail():
        raise ConnectionError("no route to Qdrant")

    with client() as http:
        assert 'authpilot_store_up{store="index"} 1.0' in http.get("/metrics").text
        monkeypatch.setattr(http.app.state.rag.retriever.index, "count", fail)
        text = http.get("/metrics").text
    assert 'authpilot_store_up{store="index"} 0.0' in text
    assert 'authpilot_store_up{store="audit"} 1.0' in text


def test_metrics_count_requests_and_name_nobody(client, database):
    key = AccessKeys(database).add("dana", "radiology")
    with client() as http:
        http.post(
            "/v1/check",
            json={**BODY, "patient_id": "1042"},
            headers={"Authorization": f"Bearer {key}"},
        )
        text = http.get("/metrics").text
    assert 'authpilot_requests_total{outcome="answered",route="check"}' in text
    assert 'authpilot_request_seconds_bucket{kind="full_check",le="15.0"}' in text
    assert 'authpilot_verdicts_total{verdict="missing_evidence"}' in text
    assert "authpilot_index_chunks" in text
    assert "1042" not in text and "dana" not in text and "radiology" not in text
