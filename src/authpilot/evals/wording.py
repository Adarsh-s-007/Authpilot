"""Score how well a request is read when staff write it in their own words.

evals/golden/messages.yaml has a message for each golden case. A small model wrote them from the
facts of the case, in several styles, and code checked that no fact was lost. Reading one must give
the facts back.
"""

from collections.abc import Callable, Mapping
from pathlib import Path

import yaml

from authpilot.agent.intake import Intake
from authpilot.agent.rules import sites_in, state_code
from authpilot.evals.dataset import GoldenCase
from authpilot.evals.metrics import wilson_interval
from authpilot.rag.llm import LLMOutputError
from authpilot.schemas import PARequest

MESSAGES = Path("evals/golden/messages.yaml")

# What decides the answer. The wording of the procedure and of the site does not matter.
FACTS: Mapping[str, Callable[[PARequest], object]] = {
    "payer": lambda request: (request.payer, request.lob),
    "code": lambda request: request.code,
    "patient": lambda request: request.patient_id,
    "date": lambda request: request.date_of_service,
    "site": lambda request: sites_in(request.site_of_service or ""),
    "state": lambda request: state_code(request.state or ""),
}


def load_messages(path: Path = MESSAGES) -> dict[str, str]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def misread(expected: PARequest, intake: Intake) -> list[str]:
    """The facts that came back wrong. A question instead of a request counts as all of them."""
    if intake.request is None:
        return list(FACTS)
    return [name for name, fact in FACTS.items() if fact(expected) != fact(intake.request)]


def run_wording(
    cases: list[GoldenCase],
    messages: Mapping[str, str],
    read: Callable[[str], Intake],
    log: Callable[[str], None] = print,
) -> dict:
    rows = []
    for case in cases:
        if case.id not in messages:
            continue
        try:
            wrong = misread(case.request, read(messages[case.id]))
        except LLMOutputError:
            wrong = list(FACTS)
        rows.append({"id": case.id, "wrong": wrong})
        log(f"{'WRONG' if wrong else 'ok':<6} {case.id}{': ' if wrong else ''}{', '.join(wrong)}")
    summary = {"read_correctly": _share([not row["wrong"] for row in rows])}
    for name in FACTS:
        summary[f"{name}_right"] = _share([name not in row["wrong"] for row in rows])
    return {"summary": summary, "cases": rows}


def _share(values: list[bool]) -> dict:
    low, high = wilson_interval(sum(values), len(values))
    return {
        "value": round(sum(values) / len(values), 4),
        "ci95": [round(low, 4), round(high, 4)],
        "n": len(values),
    }
