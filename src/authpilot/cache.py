"""Answer a question again without a model if it was asked before in other words.

Only for questions without a patient. Two charts can differ in one number and need opposite
verdicts, and an embedding hardly sees that difference.

The key holds everything that decides which rule applies: payer, plan, code, day, and the text of
the policies in force. So a policy update makes the old answers unreachable. Under one key there
are few questions, which are compared here. Close wording is not enough: numbers, states, sites of
service and words that limit a question must be the same.
"""

import hashlib
import json
import logging
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

from redis import Redis, RedisError

from authpilot.agent.rules import SITES, STATES
from authpilot.retrieval.embed import Embedder
from authpilot.schemas import CheckResult, LineOfBusiness

logger = logging.getLogger(__name__)

THRESHOLD = 0.8
DAY_S = 24 * 60 * 60
MAX_QUESTIONS = 50  # per key, so that comparing them stays fast

_STATE_CODES = {name.lower(): code for name, code in STATES.items()}
# Longest first, so that "West Virginia" is not read as "Virginia". Codes only in capitals.
_STATE = re.compile(
    rf"\b(?:(?i:{'|'.join(sorted(STATES, key=len, reverse=True))})|{'|'.join(STATES.values())})\b"
)
# "Do we need a PA?" is about prior authorization and not about Pennsylvania.
_PRIOR_AUTH = re.compile(
    r"\b(?i:an?|the|any|need|needs|require|requires|get|without|no) PA\b|"
    r"(?:^|[.?!] )PA\b|\bPA (?i:required|needed|necessary|request|rules?|or|\?)"
)
_LIMITING = re.compile(
    r"\b(?:not|no|non|without|except|unless|only|repeat|second|bilateral|emergency|urgent|hospital|"
    r"child|children|pediatric|minor|newborn)\b|n't\b",
    re.I,
)


@dataclass(frozen=True)
class Question:
    payer: str
    lob: LineOfBusiness
    code: str
    day: date
    text: str  # without identifiers
    kind: str = "message"


@dataclass
class SemanticCache:
    redis: Redis
    embedder: Embedder
    # A fingerprint of the policy text in force for a payer and plan on a day.
    policies: Callable[[str, LineOfBusiness, date], str]
    models: str  # what else decides the answer: the models and their routes
    threshold: float = THRESHOLD
    ttl_s: int = DAY_S

    def find(self, question: Question) -> CheckResult | None:
        try:
            entries = [json.loads(raw) for raw in self.redis.hvals(self._key(question))]
        except RedisError as error:
            logger.warning("The cache cannot be read: %s", error)
            return None
        details = details_of(question.text)
        entries = [entry for entry in entries if details_of(entry["text"]) == details]
        if not entries:
            return None
        vector = self.embedder.embed_query(question.text)
        best = max(entries, key=lambda entry: _cosine(vector, entry["vector"]))
        if _cosine(vector, best["vector"]) < self.threshold:
            return None
        found = CheckResult.model_validate(best["answer"])
        # This answer cost no model call.
        spent = {"calls": [], "input_tokens": 0, "output_tokens": 0}
        return found.model_copy(update={"from_cache": True, **spent})

    def store(self, question: Question, answer: CheckResult) -> None:
        entry = {
            "text": question.text,
            "vector": self.embedder.embed_query(question.text),
            "answer": answer.model_dump(mode="json"),
        }
        key = self._key(question)
        try:
            if self.redis.hlen(key) < MAX_QUESTIONS:
                self.redis.hset(key, _digest(question.text), json.dumps(entry))
                self.redis.expire(key, self.ttl_s)
        except RedisError as error:
            logger.warning("The cache cannot be written: %s", error)

    def _key(self, question: Question) -> str:
        policies = self.policies(question.payer, question.lob, question.day)
        parts = (question.payer, question.lob, question.code, question.day.isoformat())
        return ":".join(("authpilot", question.kind, *parts, _digest(policies + self.models)))


def details_of(text: str) -> tuple[frozenset[str], ...]:
    """What must be the same in two questions with the same answer."""
    text = _PRIOR_AUTH.sub("prior authorization", text)
    return (
        frozenset(number.lstrip("0") for number in re.findall(r"\d+", text)),
        frozenset(_STATE_CODES.get(found.lower(), found) for found in _STATE.findall(text)),
        frozenset(name for name, pattern in SITES if pattern.search(text)),
        frozenset(found.lower() for found in _LIMITING.findall(text)),
    )


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True)) / (math.hypot(*a) * math.hypot(*b))
