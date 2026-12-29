"""What the traces say, and what they must not say."""

import pytest
from fastapi.testclient import TestClient
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from test_agent import SENTENCE, request, scripted
from test_llm import model, server  # noqa: F401  (a fixture)

from authpilot.api import create_app
from authpilot.config import Settings, get_settings
from authpilot.fhir.record import BundleRecordSource
from authpilot.ops import tracing
from authpilot.ops.audit import AuditLog
from authpilot.ops.database import open_database
from authpilot.rag.llm import LLMOutputError
from authpilot.rag.prompt import DraftCheck


@pytest.fixture
def spans(monkeypatch):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(tracing, "_tracer", provider.get_tracer("test"))
    return exporter


def test_a_request_is_one_trace_of_steps_tools_and_searches(make_rag, make_agent, tmp_path, spans):
    database = open_database("sqlite://")
    rag = make_rag(None, BundleRecordSource(tmp_path))
    with TestClient(create_app(rag, make_agent(scripted()), database)) as http:
        http.post("/v1/requests", json={"text": SENTENCE})
    done = {span.name: span for span in spans.get_finished_spans()}
    assert len({span.context.trace_id for span in done.values()}) == 1
    assert {"read_chart", "check_criterion", "fhir/get_chart", "request-drafter/draft"} <= set(done)

    root = done["POST /v1/requests"]
    assert root.parent is None
    assert root.attributes["authpilot.requirement"] == "required"
    assert done["fhir/get_chart"].parent.span_id == done["read_chart"].context.span_id
    assert "policy-search/search_policy" in done
    search = done["policy-search/read_list"].attributes
    assert search["openinference.span.kind"] == "RETRIEVER"
    assert '"version": "v2"' in search["retrieval.documents.0.document.metadata"]

    # The audit log leads to the trace, and no trace leads to the patient.
    [entry] = AuditLog(database).find()
    assert entry["trace_id"] == f"{root.context.trace_id:032x}"
    assert "1042" not in str([dict(span.attributes) for span in done.values()])


def test_a_question_without_a_patient_ends_after_the_list(make_agent, spans):
    make_agent(scripted()).check(request(patient_id=None))
    done = {span.name for span in spans.get_finished_spans()}
    assert "policy-search/read_list" in done
    assert "policy-search/search_policy" not in done


def test_a_model_call_has_its_tokens_and_price_but_not_its_text(server, spans):  # noqa: F811
    server["headers"] = {"x-litellm-model-name": "openai/qwen3.5-4b"}
    model(server).generate("system", "the chart", DraftCheck)
    model(server, trace_content=True).generate("system", "the chart", DraftCheck)
    plain, full = (dict(span.attributes) for span in spans.get_finished_spans())
    assert plain["llm.model_name"] == "qwen3.5-4b"
    assert (plain["llm.token_count.prompt"], plain["llm.token_count.completion"]) == (12, 3)
    assert plain["llm.cost.total"] == pytest.approx((12 * 0.041 + 3 * 0.060) / 1e6)
    assert "the chart" not in str(plain)
    assert full["llm.input_messages.1.message.content"] == "the chart"


def test_a_failure_is_marked_without_its_message(server, spans):  # noqa: F811
    server["content"] = '{"note": "the chart"}'
    with pytest.raises(LLMOutputError):
        model(server).generate("system", "user", DraftCheck)
    [span] = spans.get_finished_spans()
    assert span.status.description == "LLMOutputError"
    assert "the chart" not in span.to_json()


def test_only_our_own_spans_are_sent(monkeypatch):
    monkeypatch.setattr(tracing, "_tracer", tracing._tracer)  # put back after the test
    settings = Settings(_env_file=None, otlp_endpoint="http://127.0.0.1:9/v1/traces")
    provider = tracing.start_tracing(settings)
    assert provider is not None
    provider.shutdown()  # before there is anything to send
    assert trace.get_tracer_provider() is not provider


def test_tracing_is_off_without_a_collector():
    assert tracing.start_tracing(get_settings()) is None
