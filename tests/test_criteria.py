"""The model is scripted, so these tests cover what code does with its answers."""

from datetime import date
from unittest.mock import ANY

import pytest
from conftest import ScriptedModel
from pydantic import ValidationError
from test_statements import chunks

from authpilot.agent.criteria import CriteriaChecker
from authpilot.agent.statements import read_sections, to_criteria
from authpilot.fhir.record import ChartEntry
from authpilot.schemas import LineOfBusiness, PARequest

TODAY = date(2026, 12, 22)
REQUEST = PARequest(
    payer="uhc",
    lob=LineOfBusiness.COMMERCIAL,
    code="72148",
    procedure="Lumbar MRI",
    date_of_service=TODAY,
)
CHART = [
    ChartEntry("Patient/1", "Patient: age 40", age=40),
    ChartEntry("Condition/back", "Back pain", "Back pain", days_ago=90),
    ChartEntry("Procedure/pt", "Physical therapy", "Physical therapy", 80, 40, is_course=True),
    ChartEntry("Procedure/visit", "Office visit. Never attended physical therapy.", "Visit", 5),
]


def criterion(*lines):
    [section] = read_sections(chunks(*lines), TODAY)
    [found] = to_criteria(section, [1])
    return found


def answers(**by_text):
    """Judge by the first criterion text that the prompt contains."""

    def judge(prompt):
        asked = prompt.split("<criterion>")[1]
        verdict, entries = next(v for text, v in by_text.items() if text.replace("_", " ") in asked)
        return {
            "entries": entries,
            "shows": "As procedure-1 shows.",
            "verdict": verdict,
        }

    return ScriptedModel(Judgement=judge)


def judge(model, *lines, **options):
    result, _, _ = CriteriaChecker(model).judge(REQUEST, criterion(*lines), CHART, **options)
    return result


def test_labels_become_references_and_the_policy_is_cited():
    result = judge(answers(Pain=("met", ["condition-1", "procedure-1"])), "Pain that radiates")
    assert result.verdict == "met"
    assert result.criterion == "Pain that radiates"
    assert result.evidence == ["Condition/back", "Procedure/pt"]
    assert result.rationale == "As Procedure/pt shows."
    assert result.citations[0].doc_id == "uhc/policy"


def test_a_verdict_without_an_entry_counts_as_missing_evidence():
    result = judge(answers(Pain=("not_met", [])), "Pain that radiates")
    assert result.verdict == "missing_evidence"


def test_the_model_cannot_wave_through_a_short_treatment():
    result = judge(answers(trial=("met", ["procedure-1"])), "Failure of a 6-week trial")
    assert result.verdict == "not_met"
    assert result.rationale.startswith("The recorded treatment lasted less than 6 weeks.")


def test_an_exception_is_checked_only_if_the_criterion_is_not_met():
    text = "Failure of treatment, unless a red flag is present"
    model = answers(Failure=("not_met", ["procedure-1"]), red_flag=("met", ["condition-1"]))
    result = judge(model, text)
    assert result.verdict == "met"
    assert result.rationale.startswith("The policy's exception applies.")
    assert result.evidence == ["Condition/back"]
    model = answers(Failure=("met", ["procedure-1"]))
    assert judge(model, text).verdict == "met"
    assert len(model.calls) == 1


@pytest.mark.parametrize(
    ("first", "second", "verdict"),
    [
        (("met", ["condition-1"]), None, "met"),
        (("missing_evidence", []), ("met", ["condition-1"]), "met"),
        # An attempt that fell short outweighs an alternative that the chart does not mention.
        (("not_met", ["procedure-1"]), ("missing_evidence", []), "not_met"),
        # The patient's age is not an attempt.
        (("not_met", ["patient-1"]), ("missing_evidence", []), "missing_evidence"),
        (("not_met", ["patient-1"]), ("not_met", ["patient-1"]), "not_met"),
    ],
)
def test_alternatives(first, second, verdict):
    model = answers(Alpha=first, Beta=second)
    result = judge(model, "One of the following:", "- Alpha; or", "- Beta")
    assert result.verdict == verdict
    assert "<criterion>\nOne of the following:\nAlpha\n</criterion>" in model.calls[0][1]
    assert len(model.calls) == (1 if second is None else 2)


def test_a_rule_that_excludes_patients_is_put_the_other_way_round():
    def says(excluded):
        return ScriptedModel(
            ExclusionCheck={
                "entries": ["condition-1"],
                "shows": "Yes.",
                "excluded": excluded,
            }
        )

    rule = "The device is not covered for back pain."
    for excluded, verdict in (
        ("yes", "not_met"),
        ("no", "met"),
        ("cannot_tell", "missing_evidence"),
    ):
        assert judge(says(excluded), rule).verdict == verdict
    # Code settles an age limit, whatever the model says.
    result = judge(says("no"), "The device is not covered over 30 years of age.")
    assert (result.verdict, result.evidence) == ("not_met", ["Patient/1"])
    assert judge(says("no"), "Not covered over 40 years of age.").verdict == "met"


def test_one_item_of_an_exclusion_list_is_enough_to_exclude():
    def check(prompt):
        fits = "Insomnia" in prompt.split("<criterion>")[1]
        return {
            "entries": ["condition-1"],
            "shows": "",
            "excluded": "yes" if fits else "no",
        }

    model = ScriptedModel(ExclusionCheck=check)
    lines = ("Not covered for any of the following:", "- Snoring", "- Insomnia")
    assert judge(model, *lines).verdict == "not_met"
    assert judge(model, *lines[:2], "- Depression").verdict == "met"


@pytest.mark.parametrize(
    ("alpha", "beta", "gamma", "verdict"),
    [
        ("met", "met", "not_met", "met"),
        ("met", "not_met", "missing_evidence", "not_met"),
        ("not_met", "not_met", "met", "met"),
    ],
)
def test_a_list_can_mix_and_with_or(alpha, beta, gamma, verdict):
    entries = ["condition-1"]
    model = answers(Alpha=(alpha, entries), Beta=(beta, entries), Gamma=(gamma, entries))
    result = judge(model, "Covered if:", "- Alpha; and", "- Beta; or", "- Gamma")
    assert result.verdict == verdict


def test_rules_elsewhere_in_the_policy_can_exclude_the_patient():
    rules = read_sections(chunks("Not covered with a metal clip.", "Not covered for pain."), TODAY)
    fits = {"s1": {"about": "clip", "fits": "no"}, "s2": {"about": "pain", "fits": "maybe"}}
    checker = CriteriaChecker(ScriptedModel(Exclusions=fits))
    [found], _ = checker.exclusions(REQUEST, CHART, rules)
    assert (found.text, found.is_aside) == ("Not covered for pain.", True)
    assert checker.exclusions(REQUEST, CHART, [])[0] == []


def test_a_denied_treatment_is_disputed():
    words = {"entry": "procedure-2", "words": "Never attended physical therapy"}
    checker = CriteriaChecker(ScriptedModel(Denials={"denials": [words]}))
    disputed, _ = checker.disputed(CHART)
    assert disputed == {
        "Procedure/pt": "Procedure/pt is on record, but Procedure/visit says "
        '"Never attended physical therapy".'
    }
    result = judge(answers(Therapy=("met", ["procedure-1"])), "Therapy", disputed=disputed)
    assert result.verdict == "missing_evidence"
    result = judge(answers(Visit=("met", ["procedure-2"])), "Visit", disputed=disputed)
    assert result.verdict == "met"


@pytest.mark.parametrize(
    "denial",
    [
        {"entry": "procedure-2", "words": "Never had an injection"},  # not in the note
        {"entry": "procedure-2", "words": "Office visit"},  # denies nothing on record
        {"entry": "condition-1", "words": "Never attended physical therapy"},  # another entry
    ],
)
def test_a_denial_that_cannot_be_traced_is_ignored(denial):
    checker = CriteriaChecker(ScriptedModel(Denials={"denials": [denial]}))
    assert checker.disputed(CHART)[0] == {}


def test_a_section_is_picked_by_number():
    sections = [
        *read_sections(chunks("Background.", path=["Other"]), TODAY),
        *read_sections(chunks("Pain."), TODAY),
    ]

    def pick(number, sections=sections):
        model = ScriptedModel(SectionChoice={"rationale": "", "section": number})
        return CriteriaChecker(model).pick_section(REQUEST, CHART, sections)[0], model

    picked, model = pick(2)
    assert picked == sections[1]
    assert "Never attended physical therapy" in model.calls[0][1]
    with pytest.raises(ValidationError):
        pick(3)
    # There is nothing to choose from.
    assert pick(1, sections=sections[:1]) == (sections[0], ANY)
    assert pick(1, sections=[]) == (None, ANY)


def test_only_statements_labelled_as_criteria_are_kept():
    [section] = read_sections(chunks("Rules:", "- Pain.", "- Stop after a year."), TODAY)
    model = ScriptedModel(Labels={"s1": "criterion", "s2": "later_treatment"})
    found, _ = CriteriaChecker(model).select(REQUEST, "age 40", ["Back pain"], section)
    assert [item.render() for item in found] == ["Pain."]


def select(labels, subjects, *lines):
    [section] = read_sections(chunks(*lines), TODAY)
    subjects = {name: {"about": "", "label": label} for name, label in subjects.items()}
    model = ScriptedModel(Labels=labels, Subjects=subjects)
    found, _ = CriteriaChecker(model).select(REQUEST, "age 40", ["Back pain"], section)
    return [item.render() for item in found], model


def test_a_second_reading_drops_rules_for_other_patients():
    lines = ("Must have pain.", "Must be depressed.", "Must have an x-ray.")
    first = {"s1": "criterion", "s2": "criterion", "s3": "background"}
    found, model = select(first, {"s1": "background", "s2": "other_case"}, *lines)
    assert found == ["Must have pain."]
    assert "Label s1, s2 for this request." in model.calls[1][1]
    # If every criterion were dropped, the second reading would be the one that is wrong.
    found, _ = select(first, {"s1": "other_case", "s2": "other_case"}, *lines)
    assert found == ["Must have pain.", "Must be depressed."]


def test_a_covered_condition_is_a_criterion_and_no_introduction():
    text = "The device is covered for the treatment of back pain."
    assert select({"s1": "background"}, {}, text)[0] == [text]
    assert select({"s1": "other_case"}, {}, text)[0] == []


def test_a_verdict_that_says_the_chart_is_silent_is_missing_evidence():
    says = {
        "entries": ["procedure-2"],
        "shows": "It does not mention a test.",
        "verdict": "not_met",
    }
    assert judge(ScriptedModel(Judgement=says), "Successful test").verdict == "missing_evidence"


@pytest.mark.parametrize(
    ("text", "verdict", "applies"),
    [
        ("Once a cyst is found, repeat scans are covered.", "missing_evidence", False),
        ("Once a cyst is found, repeat scans are covered.", "met", True),
        ("A cyst was found.", "missing_evidence", True),
    ],
)
def test_a_rule_for_a_case_that_the_chart_does_not_show_does_not_apply(text, verdict, applies):
    says = {"entries": ["condition-1"], "shows": "", "verdict": verdict}
    checker = CriteriaChecker(ScriptedModel(Judgement=says))
    assert checker.judge(REQUEST, criterion(text), CHART)[1] is applies
