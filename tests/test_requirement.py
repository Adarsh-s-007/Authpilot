"""Rules in the wording of the UnitedHealthcare list, with made-up rows."""

import pytest
from conftest import ScriptedModel, make_policy

from authpilot.agent.requirement import Facts, RequirementChecker
from authpilot.agent.rules import About, read_rule
from authpilot.config import Chunking, get_settings
from authpilot.ingest.chunk import chunk_sections
from authpilot.ingest.manifest import load_manifest
from authpilot.ingest.pipeline import build_chunks
from authpilot.ingest.sections import Block, Section
from authpilot.schemas import DocKind, LineOfBusiness, PARequest, Retrieval, RetrievedChunk

ADULTS = "Prior authorization required for members age 18 and older"
HOSPITAL = (
    "Prior authorization only required when requesting service in an outpatient hospital setting."
)
SURGERY_CENTER = "Prior authorization not required if performed at a participating ASC."
STATES = "Prior authorization is not required for care providers in Alaska, Texas and Utah."
REVIEW = (
    "Prior authorization is required for all states. In addition, site of service will be reviewed "
    "as part of the prior authorization process for the following codes except in Alaska and Texas."
)


def row(*lines, heading="Joint procedures"):
    blocks = [
        Block(text=line, kind="codes" if line[:1].isdigit() else "note", page=1) for line in lines
    ]
    [chunk] = chunk_sections(make_policy(), [Section(path=[heading], blocks=blocks, group="row-1")])
    return chunk


def check(rows, facts=None, code="29881", listed=None, procedure="Knee surgery", **answers):
    model = ScriptedModel(**answers)
    request = PARequest(
        payer="uhc",
        lob=LineOfBusiness.COMMERCIAL,
        code=code,
        procedure=procedure,
        date_of_service="2026-12-22",
    )
    retrieval = Retrieval(
        results=[RetrievedChunk(chunk=chunk, score=1) for chunk in rows],
        diagnosis_listed={} if listed is None else {rows[0].group: listed},
    )
    answer, notes, _ = RequirementChecker(model).check(request, facts or Facts(), retrieval)
    return answer, notes, model


@pytest.mark.parametrize(
    ("facts", "status"),
    [
        (Facts(), "conditional"),
        (Facts(age=12, site="outpatient hospital"), "not_required"),
        (Facts(age=40, site="Hospital outpatient department"), "required"),
        (Facts(age=40, site="ambulatory surgery center"), "not_required"),
        (Facts(age=40, site="participating ASC"), "not_required"),
        (Facts(age=40, site="office"), "not_required"),
        (Facts(age=40, site="outpatient"), "conditional"),
        (Facts(age=40, site="outpatient hospital", state="TX"), "not_required"),
        (Facts(age=40, site="outpatient hospital", state="texas"), "not_required"),
        (Facts(age=40, site="outpatient hospital", state="OH"), "required"),
    ],
)
def test_site_state_and_age(facts, status):
    answer, _, model = check([row(ADULTS, HOSPITAL, SURGERY_CENTER, STATES, "29881")], facts)
    assert answer.status == status
    assert model.calls == []


def test_assumptions_are_reported():
    _, notes, _ = check([row(ADULTS, STATES, "29881")])
    assert notes[0] == "The patient's age is not known. The answer assumes an adult."
    assert notes[1].startswith("An exemption may apply:")


def test_a_review_exemption_does_not_waive_authorization():
    answer, notes, _ = check([row(REVIEW, "29881")], Facts(state="TX"))
    assert answer.status == "required"
    assert notes == []


@pytest.mark.parametrize(
    ("code", "listed", "status"),
    [
        ("29881", None, "required"),
        ("29881", True, "required"),
        ("29882", None, "required"),
        ("29882", True, "not_required"),
        ("29882", False, "required"),
    ],
)
def test_a_starred_note_covers_only_starred_codes(code, listed, status):
    exempt = "*Prior authorization not required for the following diagnosis codes:"
    chunk = row("Prior authorization required", "29881 29882*", exempt)
    assert check([chunk], code=code, listed=listed)[0].status == status


def test_codes_follow_the_line_above_them():
    chunk = row(
        "Prior authorization required for all members",
        "Notification or prior authorization required for the following regardless of diagnosis "
        "code:",
        "29881",
        "Notification or prior authorization required for the following when submitted with a "
        "diagnosis code F64.0 or F64.1:",
        "29882",
    )
    assert read_rule(chunk, "29881").conditions == []
    assert [c.about for c in read_rule(chunk, "29882").conditions] == [About.LISTED_DIAGNOSES]
    assert check([chunk], code="29882")[0].status == "conditional"


def test_a_diagnosis_in_words_is_compared_by_the_model():
    chunk = row("Prior authorization required for all members with type 2 diabetes diagnosis.")
    chunk.codes.append("E2103")
    assert check([chunk], code="E2103")[0].status == "conditional"
    facts = Facts(conditions=["Type 2 diabetes mellitus (E11.9)"])
    answer, _, model = check([chunk], facts, code="E2103", Comparison={"answer": "yes"})
    assert answer.status == "required"
    assert "Second: A patient with a type 2 diabetes diagnosis" in model.calls[0][1]
    answer, _, _ = check([chunk], facts, code="E2103", Comparison={"answer": "no"})
    assert answer.status == "not_required"
    answer, _, _ = check([chunk], facts, code="E2103", Comparison={"answer": "unsure"})
    assert answer.status == "conditional"


def test_a_cost_limit_depends_on_the_cost_unless_the_row_names_the_service():
    limit = (
        "Prior authorization required only for codes listed with a retail purchase or cumulative "
        "rental cost of more than $1,000."
    )
    always = "Power mobility devices require prior authorization regardless of the cost."
    assert check([row(limit, "29881")])[0].status == "conditional"
    answer, _, _ = check([row(limit, always, "29881")], Comparison={"answer": "yes"})
    assert answer.status == "required"


def test_the_strictest_row_wins():
    limited = row(HOSPITAL, "29881", heading="Site of service")
    general = row("Prior authorization required", "29881")
    answer, _, _ = check([limited, general], Facts(site="office"))
    assert answer.status == "required"
    assert "Joint procedures" in answer.rationale


def test_a_row_can_leave_other_states_to_another_section():
    note = (
        "*For codes 29881 & 29882 Prior authorization is required in all places of service for "
        "members receiving treatment in Arizona."
    )
    other = "For all other members see the Site of Service section"
    chunk = row("Prior authorization required for all members", "29881", note, other)
    assert check([chunk], Facts(state="AZ"))[0].status == "required"
    assert check([chunk], Facts(state="OH"))[0].status == "not_found"
    assert check([chunk])[0].status == "conditional"


def test_a_code_the_list_does_not_name_is_never_required():
    chunk = row("Prior authorization required Excludes sleep studies performed in the home.")
    answer, _, _ = check([chunk], code="95806", Comparison={"answer": "no"})
    assert answer.status == "not_found"
    assert answer.citations == []
    answer, _, _ = check([chunk], code="95806", Comparison={"answer": "yes"})
    assert answer.status == "not_required"
    assert "sleep studies performed in the home" in answer.rationale


def test_wording_that_no_pattern_covers_is_shown_to_the_reviewer():
    chunk = row("Prior authorization required", "29881", "Required only on alternate Tuesdays.")
    answer, notes, _ = check([chunk])
    assert answer.status == "required"
    assert notes == ['The row also says: "Required only on alternate Tuesdays."']


def test_every_rule_in_the_real_lists_is_understood():
    """A new monthly list with new wording fails here, before it reaches a clinic."""
    settings = get_settings()
    lists = [
        doc
        for doc in load_manifest(settings.manifest_path).documents
        if doc.policy.kind is DocKind.PA_LIST
    ]
    if not all(doc.raw_path(settings.raw_dir).exists() for doc in lists):
        pytest.skip("policies are not downloaded; run `authpilot fetch`")
    unread = {
        (doc.policy.version, code): rule.unread
        for doc in lists
        for chunk in build_chunks(doc, settings, Chunking.SECTIONS)
        for code in chunk.codes
        if (rule := read_rule(chunk, code)).unread
    }
    assert unread == {}
