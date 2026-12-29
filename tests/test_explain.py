"""Every number in an explanation must come from the chart or the policy."""

from datetime import date

import pytest

from authpilot.agent.explain import finished, from_the_chart, wrong_number
from authpilot.fhir.record import ChartEntry

SERVICE = date(2026, 12, 26)
PAIN = ChartEntry(
    "Condition/pain",
    "2026-07-26, 153 days (21 weeks and 6 days) before the service date. Condition: Low back pain",
    "Low back pain",
    days_ago=153,
)
THERAPY = ChartEntry(
    "Procedure/pt",
    "2026-10-24 to 2026-12-05, lasted 42 days (6 weeks), ended 21 days (3 weeks) before the "
    "service date. Procedure or visit: Physical therapy. 12 visits and a 14-day diary.",
    "Physical therapy",
    days_ago=63,
    days_long=42,
    is_course=True,
)
VISIT = ChartEntry(
    "Procedure/visit",
    "2026-12-10, 16 days (2 weeks and 2 days) before the service date. Procedure or visit: Visit.",
    "Visit",
    days_ago=16,
)
# Still taken, so it lasts until the date of service.
NAPROXEN = ChartEntry(
    "MedicationRequest/naproxen",
    "2026-11-02, 54 days (7 weeks and 5 days) before the service date. Medication: Naproxen",
    "Naproxen",
    days_ago=54,
    days_long=54,
)
AHI = ChartEntry(
    "Observation/ahi",
    "2026-12-10, 16 days (2 weeks and 2 days) before the service date. Observation: AHI; 22.5",
    "AHI",
    days_ago=16,
    value=22.5,
)
CHART = [PAIN, NAPROXEN, THERAPY, VISIT, AHI]
CRITERION = "Failure of a 6-week trial, and a re-evaluation after the treatment"


@pytest.mark.parametrize(
    "explanation",
    [
        "The visit was 5 days after the therapy ended.",
        "The patient was seen 16 days before the date of service.",
        "Physical therapy lasted 42 days, so the 6-week trial is complete.",
        "Therapy lasted 6 weeks, which is more than 5 weeks.",
        "Therapy ended on 2026-12-05 after 12 visits.",
        "The low back pain has lasted 5 months.",
        "The low back pain began at least 6 weeks before the service date.",
        "The AHI of 22.5 is above the limit.",
        "The record shows no treatment.",
        "A 14-day diary was kept. The service is on 2026-12-26.",
        "The visit on 2026-12-10 is within the past 6 weeks.",
        "The therapy began on 2026-10-24, which is not within the past 6 weeks.",
        "L5-S1 and ICD-10 are names.",
    ],
)
def test_true_numbers_pass(explanation):
    assert wrong_number(explanation, [CRITERION], CHART, SERVICE) == ""


@pytest.mark.parametrize(
    ("explanation", "wrong"),
    [
        ("The visit was 16 days after the therapy ended.", "16 days"),
        ("Physical therapy lasted 9 weeks.", "9 weeks"),
        ("The pain started 6 weeks before the service date.", "6 weeks"),
        ("Therapy ended on 2026-12-15.", "2026-12-15"),
        ("The AHI of 31.5 is above the limit.", "31.5"),
        ("The patient went to 19 visits.", "19"),
        ("Therapy began on 2026-10-24, within the past 6 weeks.", "within the past 6 weeks"),
    ],
)
def test_the_first_wrong_number_is_named(explanation, wrong):
    assert wrong_number(explanation, [CRITERION], CHART, SERVICE) == wrong


def test_the_facts_are_told_in_the_words_of_the_chart():
    told = from_the_chart([THERAPY, VISIT])
    assert "Physical therapy (2026-10-24 to 2026-12-05, lasted 42 days" in told
    assert "Visit (2026-12-10, 16 days" in told
    assert from_the_chart([]) == ""


def test_an_unfinished_last_sentence_is_left_out():
    assert finished("Therapy lasted 42 days. A visit confirmed that the 60") == (
        "Therapy lasted 42 days."
    )
    assert (
        finished("The AHI is 22.5 per hour (moderate).") == "The AHI is 22.5 per hour (moderate)."
    )
    assert finished("no full stop at 22.5 per hour") == "no full stop at 22.5 per hour"
