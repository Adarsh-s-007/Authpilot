"""Prometheus metrics, served at /metrics. No label names a person, a team or a patient."""

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from prometheus_client import Counter, Gauge, Histogram

from authpilot.ops.audit import IndexRun
from authpilot.schemas import CheckResult, ModelCall, RequirementStatus, Verdict

logger = logging.getLogger(__name__)

# The targets, 2 s for a lookup and 15 s for a full check, are edges of these buckets.
_SECONDS = (0.05, 0.1, 0.25, 0.5, 1, 1.5, 2, 3, 5, 7.5, 10, 15, 20, 30, 45, 60, 90, 120, 240, 480)

REQUESTS = Counter(
    "authpilot_requests_total",
    "Requests by what came of them: answered, question, or the kind of error",
    ["route", "outcome"],
)
REQUEST_SECONDS = Histogram(
    "authpilot_request_seconds",
    "Time to an answer. A lookup has no patient, and a cached answer needed no search or model",
    ["kind"],  # lookup, full_check, cached, question, form or search
    buckets=_SECONDS,
)
IN_PROGRESS = Gauge("authpilot_requests_in_progress", "Requests that wait for an answer")
REQUIREMENTS = Counter("authpilot_requirements_total", "Requirement answers", ["status"])
VERDICTS = Counter("authpilot_verdicts_total", "Verdicts on single criteria", ["verdict"])
ANSWER_CACHE = Counter(
    "authpilot_answer_cache_total", "Lookups in the cache of whole answers", ["result"]
)
MODEL_CALLS = Counter(
    "authpilot_model_calls_total",
    "Model calls. `asked` is what the router chose and `model` is what answered",
    ["task", "asked", "model", "cached"],
)
MODEL_FAILURES = Counter(
    "authpilot_model_failures_total", "Model calls without a usable answer", ["asked", "error"]
)
MODEL_SECONDS = Histogram(
    "authpilot_model_call_seconds",
    "Time of a model call, without those that the gateway had in its cache",
    ["task", "model"],
    buckets=_SECONDS,
)
TOKENS = Counter("authpilot_model_tokens_total", "Tokens, without cached calls", ["model", "kind"])
DOLLARS = Counter(
    "authpilot_model_dollars_total", "Estimated price of the tokens, from costs.yaml", ["model"]
)
STORE_UP = Gauge("authpilot_store_up", "1 if the API can use this store", ["store"])
INDEX_CHUNKS = Gauge("authpilot_index_chunks", "Policy chunks that can be searched")
INDEX_RUN_AT = Gauge("authpilot_index_run_timestamp_seconds", "When the last index run ended")
INDEX_RUN_SECONDS = Gauge("authpilot_index_run_seconds", "How long the last index run took")
INDEX_RUN_FAILED = Gauge("authpilot_index_run_failed", "1 if the last index run failed")

# Prometheus cannot see the first event of a series that did not exist before it. An alert on the
# first unlogged answer would stay silent. So everything that can be counted starts at zero.
ROUTES = ("check", "requests", "search")
OUTCOMES = (
    "answered",
    "question",
    "form",
    "refused",
    "AuditError",
    "LLMNotConfiguredError",
    "LLMOutputError",
    "LLMUnavailableError",
    "OverBudgetError",
    "PatientNotFoundError",
    "ToolCallError",
    "UnknownProcedureError",
)
for _route in ROUTES:
    for _outcome in OUTCOMES:
        REQUESTS.labels(_route, _outcome)
for _status in RequirementStatus:
    REQUIREMENTS.labels(_status.value)
for _verdict in Verdict:
    VERDICTS.labels(_verdict.value)
for _kind in ("lookup", "full_check", "cached", "question", "form", "search"):
    REQUEST_SECONDS.labels(_kind)
for _result in ("hit", "miss"):
    ANSWER_CACHE.labels(_result)


def model_answered(call: ModelCall, asked: str, dollars: float | None) -> None:
    MODEL_CALLS.labels(call.task, asked, call.model, str(call.cached).lower()).inc()
    if call.cached:
        return
    MODEL_SECONDS.labels(call.task, call.model).observe(call.seconds)
    TOKENS.labels(call.model, "input").inc(call.input_tokens)
    TOKENS.labels(call.model, "output").inc(call.output_tokens)
    if dollars is not None:
        DOLLARS.labels(call.model).inc(dollars)


def checked(check: CheckResult) -> None:
    REQUIREMENTS.labels(check.requirement.status.value).inc()
    for item in check.criteria:
        VERDICTS.labels(item.verdict.value).inc()


def look_at_stores(
    count_chunks: Callable[[], int], last_run: Callable[[], IndexRun | None]
) -> None:
    """A store that is down must not hide the other metrics."""
    with _watched("index"):
        INDEX_CHUNKS.set(count_chunks())
    with _watched("audit"):
        if run := last_run():
            INDEX_RUN_AT.set(run.at.timestamp())
            INDEX_RUN_SECONDS.set(run.seconds)
            INDEX_RUN_FAILED.set(run.error is not None)


@contextmanager
def _watched(store: str) -> Iterator[None]:
    try:
        yield
    except Exception:
        logger.exception("The %s store does not answer", store)
        STORE_UP.labels(store).set(0)
    else:
        STORE_UP.labels(store).set(1)
