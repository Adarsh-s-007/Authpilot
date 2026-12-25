"""OpenTelemetry spans for every step of a request, tool call, search and model call.

They go to any OTLP collector. The attribute names are those of OpenInference, which Phoenix and
Langfuse understand. Prompts and answers hold chart facts, so they are left out unless
AUTHPILOT_TRACE_CONTENT is on. Patient numbers are never added. FastAPI and the MCP library can send
spans too. We do not control what is in those, so they are not sent.
"""

import json
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from functools import wraps
from importlib.metadata import version
from typing import Any

from openinference.semconv.resource import ResourceAttributes
from openinference.semconv.trace import (
    DocumentAttributes,
    MessageAttributes,
    OpenInferenceSpanKindValues,
    SpanAttributes,
)
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import Span, StatusCode

from authpilot.config import Settings
from authpilot.schemas import ModelCall, Retrieval

Kind = OpenInferenceSpanKindValues

_tracer = trace.get_tracer("authpilot")


def start_tracing(settings: Settings) -> TracerProvider | None:
    """Send spans to the collector, if there is one. Without it spans cost next to nothing."""
    global _tracer
    if not settings.otlp_endpoint:
        return None
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    names = {"service.name": "authpilot", "service.version": version("authpilot")}
    provider = TracerProvider(
        resource=Resource.create({**names, ResourceAttributes.PROJECT_NAME: "authpilot"})
    )
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(settings.otlp_endpoint)))
    # Not the global provider, because the libraries would send their spans to it.
    _tracer = provider.get_tracer("authpilot")
    return provider


@contextmanager
def span(name: str, kind: Kind = Kind.CHAIN, **attributes: Any) -> Iterator[Span]:
    with _tracer.start_as_current_span(
        name, record_exception=False, set_status_on_exception=False
    ) as current:
        current.set_attribute(SpanAttributes.OPENINFERENCE_SPAN_KIND, kind.value)
        describe(current, **attributes)
        try:
            yield current
        except Exception as error:
            # The message can quote a chart, so only the type is kept.
            current.set_status(StatusCode.ERROR, type(error).__name__)
            raise


def describe(current: Span, **attributes: Any) -> None:
    for name, value in attributes.items():
        if value is not None:
            current.set_attribute(f"authpilot.{name}", value)


def traced(name: str, step: Callable[..., Awaitable]) -> Callable[..., Awaitable]:
    """Wrap a step of the agent in a span."""

    @wraps(step)
    async def run(state):
        with span(name):
            return await step(state)

    return run


def trace_id() -> str | None:
    context = trace.get_current_span().get_span_context()
    return trace.format_trace_id(context.trace_id) if context.is_valid else None


def describe_search(current: Span, found: Retrieval) -> None:
    """Which chunks of which policy versions a search returned."""
    current.set_attribute(SpanAttributes.OPENINFERENCE_SPAN_KIND, Kind.RETRIEVER.value)
    for number, item in enumerate(found.results):
        policy = item.chunk.policy
        prefix = f"{SpanAttributes.RETRIEVAL_DOCUMENTS}.{number}"
        about = {"policy": policy.doc_id, "version": policy.version, "locator": item.chunk.locator}
        for name, value in (
            (DocumentAttributes.DOCUMENT_ID, item.chunk.chunk_id),
            (DocumentAttributes.DOCUMENT_SCORE, item.score),
            (DocumentAttributes.DOCUMENT_METADATA, json.dumps(about)),
        ):
            current.set_attribute(f"{prefix}.{name}", value)


def describe_call(current: Span, call: ModelCall, asked: str, dollars: float | None) -> None:
    current.set_attribute(SpanAttributes.LLM_MODEL_NAME, call.model)
    current.set_attribute(SpanAttributes.LLM_TOKEN_COUNT_PROMPT, call.input_tokens)
    current.set_attribute(SpanAttributes.LLM_TOKEN_COUNT_COMPLETION, call.output_tokens)
    total = call.input_tokens + call.output_tokens
    current.set_attribute(SpanAttributes.LLM_TOKEN_COUNT_TOTAL, total)
    if dollars is not None:
        current.set_attribute(SpanAttributes.LLM_COST_TOTAL, dollars)
    describe(current, asked_for=asked, cached=call.cached)


def add_content(current: Span, system: str, user: str, answer: str) -> None:
    for group, number, role, content in (
        (SpanAttributes.LLM_INPUT_MESSAGES, 0, "system", system),
        (SpanAttributes.LLM_INPUT_MESSAGES, 1, "user", user),
        (SpanAttributes.LLM_OUTPUT_MESSAGES, 0, "assistant", answer),
    ):
        current.set_attribute(f"{group}.{number}.{MessageAttributes.MESSAGE_ROLE}", role)
        current.set_attribute(f"{group}.{number}.{MessageAttributes.MESSAGE_CONTENT}", content)
    current.set_attribute(SpanAttributes.OUTPUT_VALUE, answer)
