"""Comparing model plans when only one model can be loaded at a time."""

from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from authpilot.config import get_settings
from authpilot.costs import ModelCosts, load_costs
from authpilot.evals.bench import (
    NotRecordedError,
    Recorder,
    _by_task,
    record,
)
from authpilot.rag.llm import LLMOutputError, LLMResult, Usage
from authpilot.schemas import ModelCall


class Answer(BaseModel):
    text: str


class Live:
    def __init__(self, fails=False):
        self.asked = 0
        self.fails = fails

    def generate(self, system, user, schema):
        self.asked += 1
        if self.fails:
            raise LLMOutputError("cut off")
        call = ModelCall(task="Answer", model="x", input_tokens=9, output_tokens=2, seconds=1.5)
        return LLMResult(schema(text=user.upper()), "x", Usage(9, 2, (call,)))


def test_a_saved_call_is_replayed_with_its_own_time_after_the_model_is_gone(tmp_path):
    path, live = tmp_path / "bench" / "calls.jsonl", Live()
    first = Recorder(path).model("small", live).generate("s", "hi", Answer)
    again = Recorder(path).model("small").generate("s", "hi", Answer)
    assert again == first
    assert (again.output.text, again.usage.calls[0].seconds, again.model) == ("HI", 1.5, "small")
    assert live.asked == 1


def test_another_model_prompt_or_format_is_another_call(tmp_path):
    recorder = Recorder(tmp_path / "calls.jsonl")
    recorder.model("small", Live()).generate("s", "hi", Answer)

    class Other(Answer):
        more: str = ""

    for name, user, schema in (
        ("large", "hi", Answer),
        ("small", "ho", Answer),
        ("small", "hi", Other),
    ):
        with pytest.raises(NotRecordedError):
            recorder.model(name).generate("s", user, schema)


def test_an_unusable_answer_is_saved_too(tmp_path):
    path, live = tmp_path / "calls.jsonl", Live(fails=True)
    for loaded in (live, None):
        with pytest.raises(LLMOutputError, match="cut off"):
            Recorder(path).model("small", loaded).generate("s", "hi", Answer)
    assert live.asked == 1


def test_calls_add_up_by_task_and_model():
    call = ModelCall(task="Labels", model="a", input_tokens=5, output_tokens=1, seconds=0.5)
    found = _by_task([call, call, call.model_copy(update={"model": "b"})])
    assert found["Labels on a"] == {"calls": 2, "input_tokens": 10, "output_tokens": 2}
    assert found["Labels on b"]["calls"] == 1


def test_plans_take_turns_so_that_a_hot_gpu_slows_all_of_them():
    asked = []

    class Plan:
        def __init__(self, name, error=None):
            self.name, self.error = name, error

        def check(self, request):
            asked.append((request, self.name))
            if self.error:
                raise self.error

    cases = [SimpleNamespace(id=f"case-{n}", request=n) for n in (1, 2)]
    plans = {"simple": Plan("simple"), "agent": Plan("agent", NotRecordedError("large"))}
    waiting = record(cases, plans, log=lambda _: None)
    assert asked == [(1, "simple"), (1, "agent"), (2, "simple"), (2, "agent")]
    assert waiting == {"large": 2}


def test_time_and_cost_come_from_tokens_and_not_from_the_recorded_seconds():
    costs = ModelCosts(input_price=0.1, output_price=0.4, input_speed=100, output_speed=10)
    call = ModelCall(task="x", model="a", input_tokens=1000, output_tokens=50, seconds=3209)
    assert costs.seconds(call) == 15
    assert costs.dollars(call) == pytest.approx(0.00012)


def test_every_benchmarked_model_has_costs():
    settings = get_settings()
    costs = load_costs(settings.costs_path)
    assert {settings.bench_small_model, settings.bench_large_model} <= set(costs)
