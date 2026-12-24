import pytest

from authpilot.agent.compare import describe_entries, read_limits, shortfall
from authpilot.fhir.record import ChartEntry

PATIENT = ChartEntry("Patient/1", "Patient: age 40", age=40)
PAIN = ChartEntry("Condition/pain", "Back pain", "Back pain", days_ago=60)


def therapy(started=60, lasted=42):
    return ChartEntry(
        "Procedure/pt", "Therapy", "Physical therapy", started, lasted, is_course=True
    )


def visit(days_ago, name="Office visit"):
    return ChartEntry("Procedure/visit", name, name, days_ago)


def measured(value, name="Body mass index"):
    return ChartEntry("Observation/value", name, name, 5, value=value)


@pytest.mark.parametrize(
    ("text", "lengths", "recent"),
    [
        ("Failure of a 6-week trial", ["6 weeks"], []),
        ("treatment for \u2265 4 weeks", ["4 weeks"], []),
        ("opiate use (> 3 months)", ["3 months"], []),
        ("lasting 12 weeks or longer", ["12 weeks"], []),
        ("results (within the past 12 months)", [], ["12 months"]),
        ("an examination within the prior 3 months", [], ["3 months"]),
        ("up to 12 visits in 90 days", [], []),
        ("an initial 12-week period is covered", [], []),
        ("relief for less than 3 months", [], []),
        ("within 2 years following the first surgery", [], []),
        ("over 60 years of age", [], []),
        ("aged 12 to 17 years", [], []),
        ("shorter by 2.36 days", [], []),
    ],
)
def test_only_minimum_lengths_and_time_windows_are_read(text, lengths, recent):
    limits = read_limits(text)
    assert (list(limits.lengths), list(limits.recent)) == (lengths, recent)


def test_thresholds_are_read_and_a_limit_for_a_subgroup_is_not():
    limits = read_limits(
        "BMI \u2265 35 to 39.9 (or BMI \u2265 32.5 in individuals of Asian descent)"
    )
    assert limits.at_least == [35]
    assert read_limits("saturation at or below 88 percent").at_most == [88]
    assert read_limits("Age \u226565 years").ages == [65]


def test_notes_say_what_the_numbers_mean():
    chart = [PATIENT, PAIN, therapy(lasted=40), measured(33.1)]
    assert describe_entries("Failure of a 6-week trial", chart) == [
        "Patient: age 40",
        "Back pain [began at least 6 weeks before the service date]",
        "Therapy [lasted LESS THAN 6 weeks]",
        "Body mass index",
    ]
    assert describe_entries("BMI \u2265 35, age over 60 years", chart)[::3] == [
        "Patient: age 40 [40 is LESS THAN 60]",
        "Body mass index [33.1 is LESS THAN 35]",
    ]


@pytest.mark.parametrize(
    ("criterion", "cited", "verdict"),
    [
        ("Failure of a 6-week trial", [therapy(lasted=41)], "not_met"),
        ("Failure of a 6-week trial", [therapy(lasted=42)], None),
        # A long illness does not make a short treatment longer.
        ("Failure of a 6-week trial", [PAIN, therapy(lasted=40)], "not_met"),
        # Two short courses in a row add up, but overlapping days count once.
        ("Failure of a 6-week trial", [therapy(60, 21), therapy(39, 21)], None),
        ("Failure of a 6-week trial", [therapy(60, 21), therapy(50, 21)], "not_met"),
        ("Pain lasting 12 weeks or longer", [PAIN], "not_met"),
        ("BMI \u2265 40", [measured(39.9)], "not_met"),
        ("BMI \u2265 40", [measured(40)], None),
        # The number belongs to another measurement.
        ("BMI \u2265 40", [measured(9, "Apnea-hypopnea index")], None),
        ("Home test (within the past 12 months)", [visit(366, "Home test")], "not_met"),
        ("Home test (within the past 12 months)", [visit(365, "Home test")], None),
        # A recent visit does not make the test recent.
        ("Home test (within the past 12 months)", [visit(400, "Home test"), visit(3)], "not_met"),
    ],
)
def test_numbers_overrule_a_verdict(criterion, cited, verdict):
    found = shortfall(criterion, cited, cited)
    assert (found and found[0]) == verdict


def test_an_old_test_counts_even_if_the_model_cites_something_else():
    old, recent = visit(400, "Home test"), visit(3)
    found = shortfall("Home test (within the past 12 months)", [recent], [old, recent])
    assert (found.verdict, found.entries) == ("not_met", [old])


def test_a_visit_before_the_end_of_treatment_is_not_a_visit_after_it():
    criterion, chart = "Clinical re-evaluation after the treatment period", [therapy(60, 42)]
    for days_ago, verdict in ((70, "missing_evidence"), (20, "missing_evidence"), (18, None)):
        found = shortfall(criterion, [visit(days_ago)], [visit(days_ago), *chart])
        assert (found and found[0]) == verdict
