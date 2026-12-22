import json
from datetime import date

import pytest
from conftest import FakeModel
from test_fhir import SPEC

from authpilot.fhir.record import BundleRecordSource
from authpilot.fhir.scenarios import build_bundle
from authpilot.rag.baseline import BaselineRAG
from authpilot.schemas import LineOfBusiness, PARequest, RequirementStatus, Verdict


def draft(status="required", excerpts=(1,), criteria=()):
    return {
        "requirement": {"status": status, "rationale": "Because.", "excerpts": list(excerpts)},
        "criteria": [
            {
                "criterion": name,
                "rationale": "Because.",
                "verdict": verdict,
                "excerpts": list(cited),
                "evidence": list(evidence),
            }
            for name, verdict, cited, evidence in criteria
        ],
    }


@pytest.fixture
def check(index, tmp_path):
    (tmp_path / "patient.json").write_text(json.dumps(build_bundle("1042", SPEC)), "utf-8")

    def run(prepared, **changes):
        model = FakeModel(prepared)
        request = PARequest(
            **{
                "payer": "uhc",
                "lob": LineOfBusiness.COMMERCIAL,
                "code": "72148",
                "procedure": "Lumbar MRI",
                "patient_id": "1042",
                "date_of_service": date(2026, 12, 22),
                **changes,
            }
        )
        return BaselineRAG(index, model, BundleRecordSource(tmp_path)).check(request), model

    return run


def test_cited_answer_names_the_policy_version(check):
    result, model = check(draft())
    assert result.requirement.status is RequirementStatus.REQUIRED
    [citation] = result.requirement.citations
    assert (citation.doc_id, citation.version, citation.locator) == ("uhc/pa-list", "v2", "p. 1")
    assert result.human_review_required
    assert "72148" in model.prompts[0]


@pytest.mark.parametrize("status", ["required", "not_required", "conditional"])
@pytest.mark.parametrize("excerpts", [[], [0], [99]])
def test_requirement_without_a_real_citation_becomes_not_found(check, status, excerpts):
    result, _ = check(draft(status, excerpts))
    assert result.requirement.status is RequirementStatus.NOT_FOUND
    assert "Check with the payer" in result.requirement.rationale
    assert len(result.warnings) == 1


def test_superseded_policy_never_reaches_the_model(check):
    _, model = check(draft())
    assert "15830" not in model.prompts[0]
    _, model = check(draft(), date_of_service=date(2026, 11, 15))
    assert "15830" in model.prompts[0]
    assert "72148 prior authorization required" not in model.prompts[0]


def test_payer_outside_the_corpus_abstains_without_calling_the_model(check):
    result, model = check(draft(), payer="aetna")
    assert result.requirement.status is RequirementStatus.NOT_FOUND
    assert model.prompts == []


def test_criteria_keep_only_real_citations(check):
    result, _ = check(
        draft(
            criteria=[
                ("supported", "met", [1], ["Procedure/1042-pt", "Procedure/1042-pt"]),
                ("invented evidence", "met", [1], ["Procedure/made-up"]),
                ("evidence after the service date", "met", [1], ["Procedure/1042-later"]),
                ("no evidence for a negative", "not_met", [1], []),
                ("honest gap", "missing_evidence", [1], []),
                ("no policy citation", "met", [7], ["Procedure/1042-pt"]),
            ]
        )
    )
    assert [(c.criterion, c.verdict, c.evidence) for c in result.criteria] == [
        ("supported", Verdict.MET, ["Procedure/1042-pt"]),
        ("invented evidence", Verdict.MISSING_EVIDENCE, []),
        ("evidence after the service date", Verdict.MISSING_EVIDENCE, []),
        ("no evidence for a negative", Verdict.MISSING_EVIDENCE, []),
        ("honest gap", Verdict.MISSING_EVIDENCE, []),
    ]
    assert len(result.warnings) == 4


@pytest.mark.parametrize(
    ("cited", "evidence"),
    [
        ("Procedure/1042-pt: Physical therapy; completed", ["Procedure/1042-pt"]),
        ("[Procedure/1042-pt] Physical therapy", ["Procedure/1042-pt"]),
        ("Procedure/1042-ptx: Physical therapy", []),
        ("Physical therapy, see Procedure/1042-pt", []),
        ("Physical therapy", []),
    ],
)
def test_evidence_may_repeat_the_chart_line_but_must_start_with_a_real_reference(
    check, cited, evidence
):
    result, _ = check(draft(criteria=[("trial", "met", [1], [cited])]))
    [criterion] = result.criteria
    assert criterion.evidence == evidence
    assert criterion.verdict is (Verdict.MET if evidence else Verdict.MISSING_EVIDENCE)
