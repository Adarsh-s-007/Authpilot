import pytest
from conftest import FakeModel
from fastapi.testclient import TestClient
from test_baseline import draft

from authpilot.api import create_app
from authpilot.config import Settings
from authpilot.fhir.record import BundleRecordSource
from authpilot.rag.baseline import BaselineRAG
from authpilot.services import build_model

BODY = {
    "payer": "uhc",
    "lob": "commercial",
    "code": "72148",
    "procedure": "Lumbar MRI",
    "date_of_service": "2026-12-22",
}


@pytest.fixture
def client(index, tmp_path):
    def build(model):
        return TestClient(create_app(BaselineRAG(index, model, BundleRecordSource(tmp_path))))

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
        assert http.post("/v1/check", json={**BODY, "patient_id": "9"}).status_code == 404


def test_without_a_model_search_works_and_check_is_503(client):
    with client(build_model(Settings(_env_file=None))) as http:
        assert http.post("/v1/search", json=BODY).json()[0]["chunk"]["policy"]["version"] == "v2"
        response = http.post("/v1/check", json=BODY)
    assert response.status_code == 503
    assert "AUTHPILOT_LLM_BASE_URL" in response.json()["detail"]
