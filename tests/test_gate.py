"""The evaluation gate: which changes it lets in, and what its report says."""

import json
from pathlib import Path

import pytest
from conftest import make_policy
from typer.testing import CliRunner

from authpilot.cli import app
from authpilot.evals import metrics
from authpilot.evals.bench import NotRecordedError
from authpilot.evals.dataset import Expected, GoldCriterion, Source
from authpilot.evals.gate import (
    CrashesCount,
    GateConfig,
    IncompleteError,
    Part,
    Side,
    changed_cases,
    compare,
    is_blocked,
    to_markdown,
)
from authpilot.ingest.chunk import chunk_pages
from authpilot.rag.llm import LLMOutputError, LLMUnavailableError
from authpilot.schemas import CheckResult, CriterionResult, Page, PolicyCitation, RequirementAnswer

ROOT = Path(__file__).parent.parent
LIMITS = GateConfig.load(ROOT / "configs" / "gate.yaml").limits


def answer(
    case, predicted="required", expected="required", claims=(3, 3), verdict="met", wrongly_met=0
):
    right = metrics.CriterionCounts(true_positive=1, expected=1, found=1)
    wrong = metrics.CriterionCounts(false_positive=1, false_negative=1, expected=1, found=1)
    right.wrongly_met = wrongly_met
    return {
        "id": case,
        "expected": expected,
        "predicted": predicted,
        "requirement_correct": float(predicted == expected),
        "critical_error": expected == "required" and predicted == "not_required",
        "claims": list(claims),
        "criteria": vars(right if verdict == "met" else wrong),
        "verdicts": {"Six weeks of treatment": verdict},
        "latency_s": 1.0,
        "input_tokens": 100,
        "output_tokens": 10,
        "calls": [
            {
                "task": "Judgement",
                "model": "qwen3.5-4b",
                "input_tokens": 100,
                "output_tokens": 10,
                "seconds": 1.0,
            }
        ],
    }


def failed(case):
    return {
        "id": case,
        "expected": "required",
        "requirement_correct": 0.0,
        "failed": True,
        "criteria": vars(metrics.CriterionCounts(false_negative=1)),
        "calls": [],
    }


def found(case, recall=1.0):
    scores = {"recall_at_5": recall, "mrr": 1.0, "ndcg_at_10": 1.0, "out_of_force_in_top_5": 0.0}
    return {"id": case, "latency_ms": 5.0, **scores}


def side(*changed, recall=1.0):
    """Fifty cases that are right, except for the given ones."""
    rows = {f"req-{n:02}": answer(f"req-{n:02}") for n in range(50)}
    rows |= {row["id"]: row for row in changed}
    return Side({name: found(name, recall) for name in rows}, rows, asked=0)


def blockers(after, before=None):
    return [c.name for c in compare(before or side(), after, LIMITS) if c.blocks]


def test_the_same_answers_pass():
    assert blockers(side()) == []


def test_one_new_critical_error_is_too_many():
    assert blockers(side(answer("req-01", "not_required"))) == ["Critical errors"]


def test_one_more_criterion_wrongly_called_met_is_too_many():
    """The totals can hide it, or even look better."""
    after = side(answer("req-01", wrongly_met=1))
    assert blockers(after) == ["Criteria wrongly called met"]
    assert changed_cases(side(), after) == [("req-01", "**wrongly called met**")]


def test_an_old_critical_error_does_not_block_later_changes():
    old = side(answer("req-01", "not_required"))
    assert blockers(old, before=old) == []


def test_a_small_loss_is_allowed_and_a_larger_one_is_not():
    def without_support(cases):
        return side(*(answer(f"req-{n:02}", claims=(2, 3)) for n in range(cases)))

    assert blockers(without_support(3)) == []  # 3 of 150 claims are exactly 2 points
    assert blockers(without_support(4)) == ["Citation faithfulness"]
    assert blockers(side(recall=0.97)) == ["Right source in the top 5"]


def test_an_agent_that_gives_up_does_not_pass_as_a_careful_one():
    """It makes no critical error and no unsupported claim."""
    silent = [answer(f"req-{n:02}", "not_found", claims=(0, 0), verdict=None) for n in range(50)]
    assert blockers(side(*silent)) == [
        "Citation faithfulness",
        "Requirement accuracy",
        "Criterion F1",
    ]


def test_an_unusable_answer_blocks():
    assert blockers(side(failed("req-01"))) == ["Cases without a usable answer"]


def test_a_crash_is_a_failed_case_but_a_missing_model_is_not():
    class Broken:
        def __init__(self, error):
            self.error = error

        def check(self, request):
            raise self.error

    with pytest.raises(LLMOutputError, match="ValueError: no section"):
        CrashesCount(Broken(ValueError("no section"))).check(None)
    for error in (NotRecordedError("small"), LLMUnavailableError("down")):
        with pytest.raises(type(error)):
            CrashesCount(Broken(error)).check(None)


def test_a_better_version_passes():
    assert blockers(side(), before=side(answer("req-01", "not_required"), recall=0.5)) == []


def test_both_sides_need_the_same_cases():
    more = side(answer("req-99"))
    with pytest.raises(IncompleteError):
        compare(side(), more, LIMITS)


def test_parts_cover_every_case_once_and_new_cases_move_no_old_ones():
    cases = list(range(89))
    parts = [Part(n, 8).pick(cases) for n in range(1, 9)]
    assert sorted(case for part in parts for case in part) == cases
    assert all(Part(n, 8).pick([*cases, 89])[: len(p)] == p for n, p in enumerate(parts, 1))
    for text in ("0/8", "9/8"):
        with pytest.raises(ValueError):
            Part.parse(text)


def test_the_report_names_what_changed_with_the_worst_first():
    after = side(
        answer("req-01", "conditional", verdict="missing_evidence"),
        answer("req-02", "not_required"),
    )
    before = side()
    assert changed_cases(before, after) == [
        (
            "req-02",
            "**new critical error**; requirement: required → **not_required** (should be required)",
        ),
        (
            "req-01",
            "requirement: required → **conditional** (should be required); "
            "Six weeks of treatment: met → **missing_evidence**",
        ),
    ]
    text = to_markdown(compare(before, after, LIMITS), before, after, {}, ["configs/gate.yaml"])
    assert "Blocked" in text
    assert "| Critical errors | 0 | 1 | +1 | no more | ❌ |" in text
    assert "read these files by hand: `configs/gate.yaml`" in text


def write(folder, part, of, cases):
    rows = [answer(case) for case in cases]
    report = {
        "part": [part, of],
        "asked": 2,
        "retrieval": {"cases": [found(case) for case in cases]},
        "answer": {"cases": rows},
    }
    folder.mkdir(exist_ok=True)
    (folder / f"{part}.json").write_text(json.dumps(report), encoding="utf-8")


def test_a_missing_part_is_an_error_and_not_a_pass(tmp_path):
    for name in ("before", "after"):
        write(tmp_path / name, 1, 2, ["a", "c"])
    write(tmp_path / "before", 2, 2, ["b"])
    run = ["gate", "compare", "--limits", str(ROOT / "configs" / "gate.yaml")]
    run += ["--before", str(tmp_path / "before"), "--after", str(tmp_path / "after")]
    result = CliRunner().invoke(app, run)
    assert result.exit_code == 1
    assert "does not have every part" in result.output
    with pytest.raises(IncompleteError):
        Side.read(tmp_path / "nowhere")

    write(tmp_path / "after", 2, 2, ["b"])
    report = tmp_path / "report.md"
    result = CliRunner().invoke(app, [*run, "--report", str(report)])
    assert result.exit_code == 0
    text = report.read_text(encoding="utf-8")
    assert "Passed" in text and "No case has a different answer." in text
    assert "asked 4 new questions" in text


def test_the_first_run_has_nothing_to_compare_with():
    checks = compare(None, side(), LIMITS)
    assert not is_blocked(checks)
    assert "nothing to compare with" in to_markdown(checks, None, side(), {})


def test_a_claim_needs_the_text_and_the_chart_entry_that_it_cites():
    policy = make_policy("v2")
    [rule] = chunk_pages(policy, [Page(locator="p", number=1, text="72148 needs notification")])
    [criteria] = chunk_pages(
        policy, [Page(locator="p", number=2, text="Covered after six weeks of care")]
    )
    rule = rule.model_copy(update={"chunk_id": "list#1.0"})
    criteria = criteria.model_copy(update={"chunk_id": "guide#1.0"})
    chunks = {chunk.chunk_id: chunk for chunk in (rule, criteria)}
    expected = Expected(
        requirement="required",
        sources=[Source(doc=policy.doc_id, version="v2", anchor="72148")],
        criteria=[GoldCriterion(text="six weeks", verdict="met", evidence=["Procedure/1"])],
    )

    def support(source=rule, criterion="- Covered after\n  - six weeks", evidence=("Procedure/1",)):
        result = CheckResult(
            request={
                "payer": "uhc",
                "lob": "commercial",
                "procedure": "MRI",
                "date_of_service": "2026-12-22",
            },
            requirement=RequirementAnswer(
                status="required", rationale="", citations=[PolicyCitation.of(source)]
            ),
            criteria=[
                CriterionResult(
                    criterion=criterion,
                    verdict="met",
                    rationale="",
                    citations=[PolicyCitation.of(criteria)],
                    evidence=list(evidence),
                )
            ],
            retrieved=[],
            model="fake",
        )
        return metrics.supported_claims(expected, result, {0: 0}, chunks)

    assert support() == (2, 2)
    assert support(source=criteria) == (1, 2)  # the cited row does not name the code
    assert support(criterion="Covered after four weeks") == (1, 2)  # not in the policy
    assert support(evidence=()) == (1, 2)
    assert support(evidence=["Condition/9"]) == (1, 2)  # another entry than the label names


def test_the_gate_asks_the_model_that_the_routes_use():
    from authpilot.config import Settings
    from authpilot.routing import load_routes

    settings = Settings(_env_file=None)
    config = GateConfig.load(ROOT / settings.gate_path)
    assert config.model.name == settings.bench_small_model
    routes = load_routes(ROOT / settings.routing_path)
    assert {task for task, tier in routes.items() if tier != "small"} == {"DraftCheck"}
