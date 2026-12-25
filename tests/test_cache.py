"""The cache may only repeat an answer that is still right for exactly this question."""

import asyncio
import json
from dataclasses import replace
from datetime import date

import pytest
from redis import ConnectionError as RedisConnectionError

from authpilot.cache import Question, SemanticCache, details_of
from authpilot.schemas import (
    CheckResult,
    LineOfBusiness,
    PARequest,
    RequirementAnswer,
    RequirementStatus,
)

ASKED = Question(
    payer="uhc",
    lob=LineOfBusiness.COMMERCIAL,
    code="72148",
    day=date(2026, 12, 24),
    text="Does UHC need prior auth for a lumbar MRI (72148) in Ohio?",
)
AGAIN = "PA required? 72148, lumbar MRI, UHC, state OH"


class DictRedis:
    def __init__(self):
        self.data: dict[str, dict] = {}
        self.ttl: dict[str, int] = {}

    def hvals(self, key):
        return list(self.data.get(key, {}).values())

    def hlen(self, key):
        return len(self.data.get(key, {}))

    def hset(self, key, field, value):
        self.data.setdefault(key, {})[field] = value

    def expire(self, key, seconds):
        self.ttl[key] = seconds


class SameVector:
    """Every text looks alike, as similar questions do to an embedding."""

    def embed_query(self, text):
        return [0.0, 1.0] if "unlike" in text else [1.0, 0.0]


def answer(text="Required."):
    return CheckResult(
        request=PARequest(
            payer="uhc",
            lob="commercial",
            code="72148",
            procedure="Lumbar MRI",
            date_of_service=ASKED.day,
        ),
        requirement=RequirementAnswer(
            status=RequirementStatus.REQUIRED, rationale=text, citations=[]
        ),
        criteria=[],
        retrieved=["c1"],
        model="small",
        input_tokens=900,
        calls=[
            {
                "task": "Labels",
                "model": "small",
                "input_tokens": 900,
                "output_tokens": 9,
                "seconds": 1,
            }
        ],
    )


@pytest.fixture
def policies():
    return {"text": "version 1"}


@pytest.fixture
def cache(policies):
    found = SemanticCache(DictRedis(), SameVector(), lambda *_: policies["text"], "small large")
    found.store(ASKED, answer())
    return found


def test_the_same_question_in_other_words_costs_no_model_call(cache):
    found = cache.find(replace(ASKED, text=AGAIN))
    assert found.requirement == answer().requirement
    assert found.from_cache
    assert (found.calls, found.input_tokens) == ([], 0)
    assert list(cache.redis.ttl.values()) == [24 * 60 * 60]


def test_a_policy_update_makes_old_answers_unreachable(cache, policies):
    policies["text"] = "version 2"
    assert cache.find(ASKED) is None


def test_other_models_give_new_answers(cache):
    assert replace(cache, models="small larger").find(ASKED) is None


@pytest.mark.parametrize(
    "change",
    [
        {"payer": "cms"},
        {"lob": LineOfBusiness.MEDICARE},
        {"code": "72141"},
        {"day": date(2026, 12, 25)},
        {"kind": "form"},
    ],
)
def test_another_payer_plan_code_or_day_is_another_question(cache, change):
    assert cache.find(replace(ASKED, **change)) is None


@pytest.mark.parametrize(
    "text",
    [
        AGAIN.replace("OH", "KY"),
        AGAIN.replace(", state OH", ""),
        AGAIN + ", outpatient hospital",
        AGAIN + ", on 01/15/2027",
        AGAIN + ", not at home",
        AGAIN + " unlike the first",
    ],
)
def test_close_wording_with_another_detail_is_a_miss(cache, text):
    assert cache.find(replace(ASKED, text=text)) is None


def test_details_are_read_the_same_way_in_any_wording():
    assert details_of("in the hospital outpatient department, Ohio, 01/05/2027") == details_of(
        "outpatient hospital in OH on 1/5/2027"
    )
    assert details_of("Do we need a PA? PA required?") == details_of("Is prior auth needed?")
    assert details_of("clinic in PA") == details_of("office, Pennsylvania")
    assert details_of("West Virginia") != details_of("Virginia")


def test_without_redis_every_question_is_a_miss(cache):
    class Down:
        def __getattr__(self, _name):
            def fail(*_args, **_kwargs):
                raise RedisConnectionError("refused")

            return fail

    down = replace(cache, redis=Down())
    down.store(ASKED, answer())
    assert down.find(ASKED) is None


def test_the_agent_caches_questions_but_never_a_patient(make_agent, cache):
    from test_agent import SENTENCE, scripted

    model = scripted()
    agent = make_agent(model)
    agent.cache = cache = replace(cache, redis=DictRedis())
    question = "Does UnitedHealthcare require PA for a lumbar MRI, CPT 72148, for John Smith?"

    first = asyncio.run(agent.run(question)).check
    calls = len(model.calls)
    second = asyncio.run(agent.run("UnitedHealthcare: is a PA needed for lumbar MRI 72148?")).check
    assert (first.from_cache, second.from_cache) == (False, True)
    assert second.requirement == first.requirement
    assert len(model.calls) == calls
    [entries] = cache.redis.data.values()
    assert "Smith" not in json.dumps(list(entries.values()))

    for _ in range(2):
        assert not asyncio.run(agent.run(SENTENCE)).check.from_cache
    assert len(cache.redis.data) == 1
