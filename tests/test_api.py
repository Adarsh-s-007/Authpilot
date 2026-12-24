import pytest
from conftest import FakeModel, ScriptedModel
from fastapi.testclient import TestClient
from test_agent import SENTENCE, scripted

from authpilot.api import create_app
from authpilot.config import Settings
from authpilot.fhir.record import BundleRecordSource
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
def client(make_rag, make_agent, tmp_path):
    def build(model=None):
        rag = make_rag(FakeModel(), BundleRecordSource(tmp_path))
        return TestClient(create_app(rag, make_agent(model or scripted())))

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

    with client(ScriptedModel(Labels=fail)) as http:
        response = http.post("/v1/check", json={**BODY, "patient_id": "1042"})
    assert response.status_code == status
    assert "cut off" in response.json()["detail"]
