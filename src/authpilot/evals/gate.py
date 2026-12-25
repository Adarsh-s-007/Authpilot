"""Decide if a change may go in: score the golden cases before and after it, and compare.

The cases are split into parts, so that several machines can score them. A part is a report without
any policy text or model answers, because the reports of a public repository are public too.
"""

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

from authpilot.costs import ModelCosts
from authpilot.evals.bench import NotRecordedError
from authpilot.evals.metrics import NEEDS_AUTHORIZATION
from authpilot.evals.run import Checker, summarize_answers, summarize_retrieval
from authpilot.rag.llm import LLMOutputError, LLMUnavailableError
from authpilot.schemas import CheckResult, ModelCall, PARequest

MAX_ROWS = 40


class Limits(BaseModel):
    """Counts for the first three, and percentage points for the others."""

    model_config = ConfigDict(extra="forbid")

    critical_errors: int
    wrongly_met: int
    failed_cases: int
    citation_faithfulness: float
    recall_at_5: float
    requirement_accuracy: float
    criterion_f1: float


class GateModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    url: str
    sha256: str


class GateConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    limits: Limits
    model: GateModel

    @classmethod
    def load(cls, path: Path) -> "GateConfig":
        return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


@dataclass(frozen=True)
class CrashesCount:
    """A case that crashes has no usable answer. The others still get a score, and a report."""

    checker: Checker

    def check(self, request: PARequest) -> CheckResult:
        try:
            return self.checker.check(request)
        except (NotRecordedError, LLMUnavailableError):
            raise  # not the fault of the code under test
        except Exception as error:
            raise LLMOutputError(f"{type(error).__name__}: {error}") from error


class IncompleteError(ValueError):
    """Some parts or cases are missing, so there is nothing sound to compare."""


@dataclass(frozen=True)
class Part:
    """Every nth case. New cases go to the end of the file, so the others stay in their part."""

    number: int
    of: int

    @classmethod
    def parse(cls, text: str) -> "Part":
        number, _, of = text.partition("/")
        part = cls(int(number), int(of))
        if not 1 <= part.number <= part.of:
            raise ValueError(f"{text} is not a part. Write 1/8 for the first of eight.")
        return part

    def pick(self, cases: Sequence) -> list:
        return list(cases[self.number - 1 :: self.of])


@dataclass(frozen=True)
class Side:
    """All parts of one version of the code."""

    retrieval: dict[str, dict]  # rows by case
    answers: dict[str, dict]
    asked: int

    @classmethod
    def read(cls, folder: Path) -> "Side":
        reports = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))]
        numbers = sorted(report["part"][0] for report in reports)
        of = {report["part"][1] for report in reports}
        if len(of) != 1 or numbers != list(range(1, of.pop() + 1)):
            raise IncompleteError(f"{folder} does not have every part, or has one twice: {numbers}")
        return cls(
            retrieval=_by_id(row for report in reports for row in report["retrieval"]["cases"]),
            answers=_by_id(row for report in reports for row in report["answer"]["cases"]),
            asked=sum(report["asked"] for report in reports),
        )

    @property
    def summary(self) -> dict:
        return summarize_retrieval(list(self.retrieval.values())) | summarize_answers(
            list(self.answers.values())
        )


def _by_id(rows: Iterable[dict]) -> dict[str, dict]:
    return {row["id"]: row for row in rows}


@dataclass(frozen=True)
class Check:
    """One line of the report. `limit` is None if the number only informs."""

    name: str
    before: str
    after: str
    change: str
    limit: str | None = None
    blocks: bool = False


def compare(before: Side | None, after: Side, limits: Limits) -> list[Check]:
    if before and (
        before.answers.keys() != after.answers.keys()
        or before.retrieval.keys() != after.retrieval.keys()
    ):
        raise IncompleteError("Before and after were not scored on the same cases.")
    old, new = before.summary if before else None, after.summary
    checks = []
    for name, label, count in (
        ("critical_errors", "Critical errors", _critical),
        ("wrongly_met", "Criteria wrongly called met", _wrongly_met),
        ("failed_cases", "Cases without a usable answer", _failed),
    ):
        now, limit = sum(map(count, after.answers.values())), getattr(limits, name)
        was = sum(map(count, before.answers.values())) if before else now
        checks.append(
            Check(
                name=label,
                before=str(was) if before else "",
                after=str(now),
                change=f"{now - was:+d}" if before else "",
                limit=f"{limit} more" if limit else "no more",
                blocks=now - was > limit,
            )
        )
    for name, label in (
        ("citation_faithfulness", "Citation faithfulness"),
        ("recall_at_5", "Right source in the top 5"),
        ("requirement_accuracy", "Requirement accuracy"),
        ("criterion_f1", "Criterion F1"),
    ):
        limit = getattr(limits, name)
        # An agent that claims nothing has no faithfulness. That must not look like a perfect one.
        now = 100 * (new[name]["value"] or 0)
        was = 100 * (old[name]["value"] or 0) if old else now
        checks.append(
            Check(
                name=label,
                before=f"{was:.1f}%" if before else "",
                after=f"{now:.1f}%",
                change=f"{now - was:+.1f}" if before else "",
                limit=f"at most {limit:g} points less",
                # Rounded, or a loss of exactly the limit can count as more.
                blocks=round(was - now, 6) > limit,
            )
        )
    return checks


def _critical(row: dict) -> bool:
    return bool(row.get("critical_error"))


def _wrongly_met(row: dict) -> int:
    return row.get("criteria", {}).get("wrongly_met", 0)


def _failed(row: dict) -> bool:
    return bool(row.get("failed"))


def changed_cases(before: Side, after: Side) -> list[tuple[str, str]]:
    """What became different, case by case. The worst comes first."""
    found: list[tuple[int, str, str]] = []
    for case, new in after.answers.items():
        old = before.answers[case]
        notes = []
        rank = 1
        was, now = (row.get("predicted", "no answer") for row in (old, new))
        if was != now:
            right = "right" if new["requirement_correct"] else f"should be {new['expected']}"
            notes.append(f"requirement: {was} → **{now}** ({right})")
        if _wrongly_met(new) > _wrongly_met(old):
            notes.insert(0, "**wrongly called met**")
            rank = 0
        if _critical(new) and not _critical(old):
            notes.insert(0, "**new critical error**")
            rank = 0
        verdicts = new.get("verdicts") or {}
        for label, verdict in verdicts.items():
            earlier = (old.get("verdicts") or {}).get(label)
            if earlier != verdict:
                notes.append(f"{label}: {earlier or 'not found'} → **{verdict or 'not found'}**")
        if "claims" in old and "claims" in new:
            lost = [claimed - held for held, claimed in (old["claims"], new["claims"])]
            if lost[0] != lost[1]:
                notes.append(f"claims without support: {lost[0]} → **{lost[1]}**")
        sources = [side.retrieval.get(case, {}).get("recall_at_5") for side in (before, after)]
        if sources[0] != sources[1]:
            notes.append(f"sources in the top 5: {sources[0]:.0%} → **{sources[1]:.0%}**")
        if notes:
            found.append((rank, case, "; ".join(notes)))
    return [(case, note) for _, case, note in sorted(found)]


def is_blocked(checks: Iterable[Check]) -> bool:
    return any(check.blocks for check in checks)


def to_markdown(
    checks: list[Check],
    before: Side | None,
    after: Side,
    costs: dict[str, ModelCosts],
    touched: Sequence[str] = (),
) -> str:
    """`touched` are the changed files that the gate itself is made of."""
    verdict = "❌ Blocked" if is_blocked(checks) else "✅ Passed"
    lines = [f"## Evaluation gate: {verdict}", ""]
    if not before:
        lines += [
            "There is nothing to compare with, because the version before this one has no gate. "
            "These are the first numbers.",
            "",
        ]
    lines += ["| | Before | After | Change | Allowed | |", "|---|---:|---:|---:|---|---|"]
    for check in [*checks, *_costs(before, after, costs)]:
        mark = "" if check.limit is None or not before else "❌" if check.blocks else "✅"
        cells = (check.name, check.before, check.after, check.change, check.limit or "", mark)
        lines.append(f"| {' | '.join(cells)} |")
    at_risk = sum(row["expected"] in NEEDS_AUTHORIZATION for row in after.answers.values())
    lines += [
        "",
        f"{len(after.answers)} development cases. In {at_risk} of them authorization is or may be "
        "required, and saying that it is not is a critical error. "
        f"The model was asked {after.asked} new questions. All other answers were saved ones.",
    ]
    if touched:
        lines += [
            "",
            "⚠️ This change also touches what the gate is made of, so read these files by hand: "
            + ", ".join(f"`{name}`" for name in touched),
        ]
    if before:
        lines += ["", *_changes(changed_cases(before, after))]
    return "\n".join(lines) + "\n"


def _changes(changes: list[tuple[str, str]]) -> list[str]:
    if not changes:
        return ["No case has a different answer."]
    count = "One case" if len(changes) == 1 else f"{len(changes)} cases"
    lines = [f"### {count} changed", "", "| Case | What changed |", "|---|---|"]
    lines += [f"| `{case}` | {note.replace('|', '/')} |" for case, note in changes[:MAX_ROWS]]
    if len(changes) > MAX_ROWS:
        lines += ["", f"{len(changes) - MAX_ROWS} more are in the reports of this run."]
    return lines


def _costs(before: Side | None, after: Side, costs: dict[str, ModelCosts]) -> list[Check]:
    """Tokens and estimated price. They depend on the prompts alone, so any machine will do."""

    def per_check(side: Side) -> tuple[float, float]:
        calls = [ModelCall(**call) for row in side.answers.values() for call in row["calls"]]
        tokens = sum(call.input_tokens + call.output_tokens for call in calls)
        dollars = sum(costs[call.model].dollars(call) for call in calls if call.model in costs)
        return tokens / len(side.answers), 1000 * dollars / len(side.answers)

    new = per_check(after)
    old = per_check(before) if before else new
    checks = []
    for name, was, now, form in (
        ("Tokens per case", old[0], new[0], "{:,.0f}"),
        ("Estimated price of 1,000 cases", old[1], new[1], "${:.3f}"),
    ):
        change = f"{(now - was) / was:+.0%}" if before and was else ""
        checks.append(Check(name, form.format(was) if before else "", form.format(now), change))
    return checks
