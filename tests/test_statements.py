from datetime import date

import pytest
from conftest import make_policy

from authpilot.agent.statements import (
    read_exclusions,
    read_sections,
    to_criteria,
    uses_licensed_criteria,
)
from authpilot.ingest.chunk import chunk_sections
from authpilot.ingest.sections import Block, Section
from authpilot.schemas import DocKind

TODAY = date(2026, 12, 22)


def chunks(*lines, path=("Coverage",)):
    """Policy text in the form that ingestion stores: two spaces for each list level."""
    blocks = []
    for line in lines:
        text = line.lstrip()
        level = (len(line) - len(text)) // 2
        is_item = text.startswith("- ")
        blocks.append(
            Block(
                text=text.removeprefix("- "), kind="list_item" if is_item else "text", level=level
            )
        )
    policy = make_policy("1", doc_id="uhc/policy", kind=DocKind.MEDICAL_POLICY)
    return chunk_sections(policy, [Section(path=list(path), blocks=blocks)])


def numbered(*lines, **options):
    [section] = read_sections(chunks(*lines, **options), TODAY)
    return section, {
        s.number: s.text for p in section for s in (p, *p.children) if s.number is not None
    }


def texts(section, *numbers):
    return [criterion.render() for criterion in to_criteria(section, numbers)]


def test_a_list_that_needs_every_item_is_one_choice_and_several_criteria():
    section, choices = numbered(
        "Covered when all of the following are met:", "- Pain for 6 weeks; and", "- Normal x-ray"
    )
    assert choices == {1: "Covered when all of the following are met:"}
    assert texts(section, 1) == ["Pain for 6 weeks; and", "Normal x-ray"]


def test_alternatives_stay_together_as_one_criterion():
    section, choices = numbered("Covered if:", "- Age under 18; or", "- Epilepsy")
    assert list(choices) == [1]
    assert texts(section, 1) == ["Covered if:\n  - Age under 18; or\n  - Epilepsy"]


def test_a_connector_after_a_nested_list_belongs_to_the_outer_item():
    section, _ = numbered(
        "The person must also meet the following:",
        "- Both of the following:",
        "  - Weight history; and",
        "  - Psychological evaluation or",
        "- A preparatory program",
    )
    assert len(texts(section, 1)) == 1


def test_a_statement_keeps_the_items_that_explain_it():
    section, choices = numbered(
        "Limits:", "- At most four sessions per year", "  - A session is one day of treatment"
    )
    assert list(choices) == [1]
    assert texts(section, 1) == [
        "At most four sessions per year\n  - A session is one day of treatment"
    ]


def test_items_of_an_ordinary_list_are_chosen_one_by_one():
    section, choices = numbered(
        "Coverage rules:", "- The device needs training.", "- Stop after a year."
    )
    assert choices == {1: "The device needs training.", 2: "Stop after a year."}
    [criterion] = to_criteria(section, [1])
    assert criterion.context == ["Coverage rules:"]


def test_numbers_the_model_made_up_are_ignored():
    section, _ = numbered("Only one paragraph.")
    assert texts(section, 0, 7, -1) == []


def test_a_criterion_repeated_with_other_punctuation_counts_once():
    section, _ = numbered("Failure of a 6-week trial.", "Failure of a 6 week trial")
    assert len(texts(section, 1, 2)) == 1


def test_text_for_another_period_is_left_out():
    _, choices = numbered(
        "Covered from May 16, 2006 through August 13, 2007 in trials.",
        "Not covered over 60 years of age.",
    )
    assert list(choices.values()) == ["Not covered over 60 years of age."]


def test_sections_that_cannot_hold_criteria_are_left_out():
    assert read_sections(chunks("Pain that radiates.", path=["Definitions"]), TODAY) == []
    licensed = chunks(
        "Surgery is proven and medically necessary in certain circumstances.",
        "For clinical coverage criteria, refer to the InterQual criteria.",
    )
    assert read_sections(licensed, TODAY) == []
    assert uses_licensed_criteria(licensed) == ["PA list"]


def test_lists_and_lines_that_say_nothing_about_the_patient_are_left_out():
    _, choices = numbered(
        "The following procedures are proven and medically necessary for obesity:",
        "- Gastric bypass",
        "Conditions that would contraindicate the injection include:",
        "- Abscess",
        "Apnea is defined as a pause in breathing.",
        "See Benefit Considerations",
        "Limits:",
        "- The index is calculated over two hours",
        "- CT if MRI is contraindicated",
        "Pain is defined as:",
        "- Lasting 12 weeks; and",
        "- Not after surgery",
    )
    assert list(choices.values()) == ["CT if MRI is contraindicated", "Pain is defined as:"]


@pytest.mark.parametrize(("age", "expected"), [(15, 1), (30, 1), (8, 0), (None, 2)])
def test_a_list_for_another_age_group_is_left_out(age, expected):
    text = chunks(
        "In adults aged 18 years or older, covered when all the following are met:",
        "- BMI over 40",
        "In adolescents aged 12 to 17 years, covered when all the following are met:",
        "- Severe obesity",
    )
    assert sum(len(section) for section in read_sections(text, TODAY, age)) == expected


def test_an_exception_is_separated_from_its_criterion():
    section, _ = numbered(
        "Failure of a 6 week trial, unless a red flag as defined in General Rules (SP-1.2)"
    )
    [criterion] = to_criteria(section, [1])
    assert criterion.defined_in == ["SP-1.2"]
    main, exception = criterion.without_exception()
    assert main.text == "Failure of a 6 week trial"
    assert exception.text == "a red flag as defined in General Rules (SP-1.2)"


@pytest.mark.parametrize(
    "line",
    [
        "Covered when the patient exhibits hypoxemia as defined below.",
        "Patients are defined using the criteria below:",
        "Patients who do not meet the criteria listed in Section B are not eligible.",
        "The MAC may determine coverage for other patients.",
        "The principal investigator must submit the protocol.",
        "No more than 20 acupuncture treatments may be administered annually.",
        "Treatment must be discontinued if the patient is not improving.",
        "After above criteria are met: MRI without contrast",
    ],
)
def test_lines_that_introduce_others_or_address_somebody_else_are_left_out(line):
    _, choices = numbered(line, "The patient must have pain.")
    assert list(choices.values()) == ["The patient must have pain."]


def test_criteria_for_a_study_are_left_out():
    _, choices = numbered(
        "CMS will review studies to determine if they meet the criteria below:",
        "- The study has a protocol.",
        "The patient must have pain.",
    )
    assert list(choices.values()) == ["The patient must have pain."]


def test_a_sentence_with_several_requirements_is_split():
    text = "Covered for patients who have a BMI over 35, have diabetes, and have tried a diet."
    assert texts(numbered(text)[0], 1) == [
        "have a BMI over 35",
        "have diabetes",
        "have tried a diet",
    ]
    two = "Covered for patients who have a BMI over 35, and have diabetes."
    assert texts(numbered(two)[0], 1) == [two]


@pytest.mark.parametrize(
    ("lines", "ways"),
    [
        (("Covered if:", "- A; and", "- B; or", "- C"), [["A; and", "B; or"], ["C"]]),
        (("Covered if:", "- A; or", "- B"), [["A; or"], ["B"]]),
        (("Covered if one of the following:", "- A", "- B"), [["A"], ["B"]]),
        (("Covered if all of the following:", "- A", "- B"), [["A", "B"]]),
    ],
)
def test_ways_to_meet_a_list(lines, ways):
    [paragraph] = numbered(*lines)[0]
    assert [[item.text for item in way] for way in paragraph.ways_to_meet] == ways


def test_only_the_condition_is_checked_and_not_the_procedure():
    [found] = to_criteria(
        numbered("MRI is medically necessary when a syrinx is suspected.")[0], [1]
    )
    assert found.claim == "a syrinx is suspected"
    assert found.render() == "MRI is medically necessary when a syrinx is suspected."


def test_exclusions_come_from_sections_that_hold_nothing_else():
    mixed = chunks("The device is not covered for snoring.", "Pain for 6 weeks.")
    only = chunks("Metal clips are non-covered:", "- Aneurysm clips", "- Heart valves")
    assert read_exclusions(mixed, TODAY) == []
    [[paragraph]] = read_exclusions(only, TODAY)
    assert [item.text for item in paragraph.children] == ["Aneurysm clips", "Heart valves"]


def test_red_flag_tables_keep_the_findings_and_drop_the_scans():
    _, choices = numbered(
        "Findings (evaluation required) | Advanced Diagnostic Imaging",
        "Suspected infection and one or more of the following:",
        "\u00b7 Fever",
        "\u00b7 Abnormal x-ray | ONE of the following:",
        "\u00b7 MRI without contrast OR",
        "\u00b7 CT",
        "Known cancer | See: Oncology",
    )
    assert list(choices.values()) == [
        "Findings (evaluation required)",
        "Suspected infection and one or more of the following:",
        "Known cancer",
    ]


def test_table_bullets_can_be_nested_and_the_first_item_has_none():
    section, _ = numbered(
        "Severe pain; and",
        "\u00b7 Loss of function; and",
        "\u00b7 A plan for one of the following:",
        "\u25e6 Surgery; or",
        "\u25e6 Referral",
        "\u00b7 Consent",
    )
    assert texts(section, 1) == [
        "Severe pain; and",
        "Loss of function; and",
        "A plan for one of the following:\n  - Surgery; or\n  - Referral",
        "Consent",
    ]


def test_a_list_of_scans_to_order_is_one_criterion():
    section, choices = numbered(
        "Once a cyst is found, the following are necessary:",
        "- MRI Brain (CPT\u00ae 70551) AND",
        "- MRI Spine without contrast",
    )
    assert list(choices) == [1]
    [found] = to_criteria(section, [1])
    assert found.claim == "Once a cyst is found, the following are necessary:"
    assert "MRI Brain" in found.render()
    assert found.is_conditional


def test_rules_about_all_other_cases_are_left_out():
    _, choices = numbered("All other uses are non-covered.", "Not covered for snoring.")
    assert list(choices.values()) == ["Not covered for snoring."]


@pytest.mark.parametrize(("age", "kept"), [(None, True), (4, True), (18, False), (40, False)])
def test_a_rule_for_children_is_left_out_for_adults(age, kept):
    rule = "The test is unproven in children and adolescents less than 18 years of age."
    assert bool(read_sections(chunks(rule), TODAY, age)) is kept


def test_a_covered_condition_is_asked_about_on_its_own():
    text = (
        "Since 2002, the device is covered for the treatment of urge incontinence. Both parts are."
    )
    [found] = to_criteria(numbered(text)[0], [1])
    assert found.is_indication
    assert found.claim == (
        "The patient is one of those covered: the treatment of urge incontinence"
    )


def test_examples_of_covered_uses_are_one_criterion():
    section, choices = numbered("Examples of what may be covered:", "- Spine", "- Head")
    assert list(choices) == [1]
    assert section[0].is_alternatives
