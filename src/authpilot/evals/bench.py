"""Compare model plans: everything on the small model, everything on the large one, or routed.

A laptop GPU holds one of the models at a time. So every model call is saved, and a run that needs a
call of the model that is not loaded stops there and continues after the models are swapped. When no
call is missing, the plans are scored from the saved calls.

The recorded seconds of a call are kept but not compared. A laptop changes its GPU's power limit
from hour to hour, and the models were recorded hours apart. So time is worked out from the tokens
of each call and the speed of its model. configs/costs.yaml holds the speeds, measured one after the
other. The latency of a case is the time of its calls, one at a time, and of the rest of the code.
"""

import hashlib
import json
import threading
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

from authpilot.evals import metrics
from authpilot.evals.dataset import GoldenCase
from authpilot.evals.run import Checker, run_answers
from authpilot.rag.llm import ChatModel, LLMOutputError, LLMResult, T, Usage
from authpilot.retrieval.embed import Embedder
from authpilot.schemas import ModelCall


class ModelCosts(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # US dollars per million tokens
    input_price: float
    output_price: float
    # tokens per second
    input_speed: float
    output_speed: float

    def dollars(self, call: ModelCall) -> float:
        spent = call.input_tokens * self.input_price + call.output_tokens * self.output_price
        return spent / 1_000_000

    def seconds(self, call: ModelCall) -> float:
        return call.input_tokens / self.input_speed + call.output_tokens / self.output_speed


def load_costs(path: Path) -> dict[str, ModelCosts]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {name: ModelCosts.model_validate(value) for name, value in raw["models"].items()}


class NotRecordedError(RuntimeError):
    """The call is not saved and its model is not loaded."""

    def __init__(self, model: str):
        super().__init__(f"{model} is not loaded")
        self.model = model


@dataclass
class Recorder:
    """Every model call so far, on disk, by model, prompt and answer format."""

    path: Path
    _calls: dict[str, dict] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def __post_init__(self):
        if self.path.exists():
            lines = self.path.read_text(encoding="utf-8").splitlines()
            self._calls = {row["key"]: row for row in map(json.loads, lines)}

    def model(self, name: str, live: ChatModel | None = None) -> "RecordedModel":
        """`live` answers what is not saved yet. Leave it out if the model is not loaded."""
        return RecordedModel(name, self, live)

    def find_or_ask(
        self, name: str, live: ChatModel | None, system: str, user: str, schema: type[T]
    ) -> dict:
        parts = json.dumps([name, system, user, schema.model_json_schema()], sort_keys=True)
        key = hashlib.sha256(parts.encode()).hexdigest()
        with self._lock:
            if key not in self._calls:
                if live is None:
                    raise NotRecordedError(name)
                self._calls[key] = row = {"key": key, **_ask(live, system, user, schema)}
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(row) + "\n")
            return self._calls[key]


@dataclass
class RecordedModel:
    name: str
    recorder: Recorder
    live: ChatModel | None

    def generate(self, system: str, user: str, schema: type[T]) -> LLMResult[T]:
        row = self.recorder.find_or_ask(self.name, self.live, system, user, schema)
        if "error" in row:
            raise LLMOutputError(row["error"])
        call = ModelCall(**row["call"] | {"model": self.name})
        usage = Usage(call.input_tokens, call.output_tokens, (call,))
        return LLMResult(schema.model_validate(row["output"]), self.name, usage)


def _ask(live: ChatModel, system: str, user: str, schema: type[T]) -> dict:
    try:
        result = live.generate(system, user, schema)
    except LLMOutputError as error:
        return {"error": str(error)}
    [call] = result.usage.calls
    return {"output": result.output.model_dump(mode="json"), "call": call.model_dump()}


def record(
    cases: list[GoldenCase], plans: Mapping[str, Checker], log: Callable[[str], None] = print
) -> Counter[str]:
    """Make every call that the loaded model can make. Returns how many cases wait for a model."""
    waiting: Counter[str] = Counter()
    for name, checker in plans.items():
        for number, case in enumerate(cases, 1):
            try:
                checker.check(case.request)
            except NotRecordedError as error:
                waiting[error.model] += 1
            except LLMOutputError as error:
                log(f"{name} {case.id}: {error}")
            if number % 10 == 0 or number == len(cases):
                log(f"{name}: {number} of {len(cases)} cases, {waiting.total()} waiting")
    return waiting


def score(
    cases: list[GoldenCase],
    plans: Mapping[str, Checker],
    embedder: Embedder,
    anchors: dict[str, list[str]],
    costs: Mapping[str, ModelCosts],
) -> dict:
    """Quality, time and cost of each plan. Needs a complete recording."""
    return {
        name: _score_plan(run_answers(cases, checker, embedder, anchors, log=lambda _: None), costs)
        for name, checker in plans.items()
    }


def _score_plan(answers: dict, costs: Mapping[str, ModelCosts]) -> dict:
    rows = [row for row in answers["cases"] if "error" not in row]
    checks = [
        {
            "id": row["id"],
            "f1": round(row.get("criteria_f1", 0), 3),
            "input_tokens": sum(call.input_tokens for call in calls),
            "output_tokens": sum(call.output_tokens for call in calls),
            "model_s": sum(costs[call.model].seconds(call) for call in calls),
            "other_s": row["latency_s"],
            "dollars": sum(costs[call.model].dollars(call) for call in calls),
        }
        for row in rows
        for calls in [[ModelCall(**call) for call in row["result"]["calls"]]]
    ]
    latencies = [check["model_s"] + check["other_s"] for check in checks]
    quality = ("requirement_accuracy", "critical_error_rate", "criterion_f1", "criteria_found")
    quality += ("verdict_accuracy", "wrongly_met_rate", "failed_cases")
    return {
        "summary": {name: answers["summary"][name] for name in quality}
        | {
            "dollars_per_1000_checks": round(
                1000 * metrics.mean([check["dollars"] for check in checks]), 3
            ),
            "model_seconds_per_check": round(
                metrics.mean([check["model_s"] for check in checks]), 1
            ),
            "latency_p50_s": round(metrics.percentile(latencies, 0.5), 1),
            "latency_p95_s": round(metrics.percentile(latencies, 0.95), 1),
        },
        "tasks": _by_task([ModelCall(**call) for row in rows for call in row["result"]["calls"]]),
        "cases": [
            {name: round(v, 5) if isinstance(v, float) else v for name, v in check.items()}
            for check in checks
        ],
    }


def _by_task(calls: list[ModelCall]) -> dict[str, dict]:
    found: dict[str, dict] = {}
    for call in calls:
        row = found.setdefault(
            f"{call.task} on {call.model}", {"calls": 0, "input_tokens": 0, "output_tokens": 0}
        )
        row["calls"] += 1
        row["input_tokens"] += call.input_tokens
        row["output_tokens"] += call.output_tokens
    return dict(sorted(found.items()))
