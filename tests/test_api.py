import pytest
from conftest import FakeModel
from fastapi.testclient import TestClient
from test_pipeline import draft

from authpilot.api import create_app
from authpilot.config import Settings
from authpilot.fhir.record import BundleRecordSource
from authpilot.services import build_model

BODY = {
    "payer": "uhc",
    "lob": "commercial",
    "code": "72148",
    "procedure": "Lumbar MRI",
    "date_of_service": "2026-12-22",
}


@pytest.fixture
def client(make_rag, tmp_path):
    def build(model):
        return TestClient(create_app(make_rag(model, BundleRecordSource(tmp_path))))

    return build


def test_health_reports_the_index_size(client):
    with client(FakeModel()) as http:
        assert http.get("/health").json() == {"status": "ok", "chunks": 3}


def test_check_returns_a_cited_answer(client):
    with client(FakeModel(draft())) as http:
        body = http.post("/v1/check", json=BODY).json()
    assert body["requirement"]["status"] == "required"
    assert body["requirement"]["citations"][0]["version"] == "v2"
    assert body["human_review_required"] is True


def test_unknown_patient_is_404(client):
    with client(FakeModel(draft())) as http:
        for path in ("/v1/check", "/v1/search"):
            assert http.post(path, json={**BODY, "patient_id": "9"}).status_code == 404


def test_unknown_procedure_without_a_code_is_422(client):
    with client(FakeModel(draft())) as http:
        response = http.post("/v1/check", json={**BODY, "code": None, "procedure": "Mystery"})
    assert response.status_code == 422
    assert "Give the CPT or HCPCS code" in response.json()["detail"]


def test_without_a_model_search_works_and_check_is_503(client):
    with client(build_model(Settings(_env_file=None))) as http:
        [found] = http.post("/v1/search", json=BODY).json()["results"]
        assert found["chunk"]["policy"]["version"] == "v2"
        response = http.post("/v1/check", json=BODY)
    assert response.status_code == 503
    assert "AUTHPILOT_LLM_BASE_URL" in response.json()["detail"]
