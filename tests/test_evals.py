import math
from pathlib import Path

import pytest
from conftest import make_policy

from authpilot.config import Chunking, get_settings
from authpilot.evals import metrics
from authpilot.evals.dataset import GoldCriterion, Source, find_label_errors, load_cases
from authpilot.evals.run import without_generated_text
from authpilot.fhir.record import BundleRecordSource
from authpilot.fhir.scenarios import write_patient_bundles
from authpilot.ingest.chunk import chunk_pages
from authpilot.ingest.manifest import load_manifest
from authpilot.ingest.parse import read_saved
from authpilot.ingest.pipeline import build_chunks
from authpilot.schemas import CriterionResult, Page, RequirementStatus

GOLDEN = Path(__file__).parent.parent / "evals" / "golden"


def chunk(text, page=1, version="v2"):
    return chunk_pages(make_policy(version), [Page(locator="p", number=page, text=text)])[0]


def source(anchor, page=1):
    return Source(doc="uhc/pa-list", version="v2", page=page, anchor=anchor)


def test_source_needs_the_right_version_page_and_phrase():
    wanted = source("six  Weeks")
    assert wanted.matches(chunk("at least SIX\nweeks of care"))
    assert not wanted.matches(chunk("at least six weeks of care", page=2))
    assert not wanted.matches(chunk("at least six weeks of care", version="v1"))
    assert not wanted.matches(chunk("at least four weeks of care"))


def test_ranking_metrics():
    ranked = [chunk("noise"), chunk("alpha"), chunk("noise again"), chunk("beta")]
    sources = [source("alpha"), source("beta")]
    assert metrics.recall_at_k(sources, ranked, 2) == 0.5
    assert metrics.recall_at_k(sources, ranked, 4) == 1.0
    assert metrics.reciprocal_rank(sources, ranked) == 0.5
    assert metrics.reciprocal_rank([source("gamma")], ranked) == 0.0
    expected = (1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3))
    assert metrics.ndcg_at_k(sources, ranked, 10) == pytest.approx(expected)


def test_ndcg_does_not_reward_repeats_or_exceed_one():
    repeated = [chunk("alpha one"), chunk("alpha two")]
    assert metrics.ndcg_at_k([source("alpha")], repeated, 10) == 1.0
    assert metrics.ndcg_at_k([source("alpha"), source("beta")], [chunk("alpha beta")], 10) == 1.0


@pytest.mark.parametrize(
    ("expected", "predicted", "critical"),
    [
        ("required", "not_required", True),
        ("conditional", "not_required", True),
        ("required", "not_found", False),
        ("not_found", "not_required", False),
        ("not_required", "required", False),
    ],
)
def test_critical_error(expected, predicted, critical):
    result = metrics.is_critical_error(RequirementStatus(expected), RequirementStatus(predicted))
    assert result is critical


def test_criteria_are_paired_once_and_need_the_same_verdict():
    def predicted(name, verdict):
        return CriterionResult(
            criterion=name, verdict=verdict, rationale="", citations=[], evidence=[]
        )

    gold = [
        GoldCriterion(text="a", verdict="met"),
        GoldCriterion(text="b", verdict="not_met"),
        GoldCriterion(text="c", verdict="met"),
        GoldCriterion(text="d", verdict="met", optional=True),
    ]
    answers = [
        predicted("a", "met"),
        predicted("b", "met"),
        predicted("d", "not_met"),
        predicted("a", "met"),
        predicted("z", "met"),
    ]
    counts = metrics.score_criteria(gold, answers, lambda x, y: float(x == y), threshold=0.5)
    # a is right, b has the wrong verdict, c is missing, d is optional, second a and z are extra.
    assert (counts.true_positive, counts.false_positive, counts.false_negative) == (1, 3, 2)
    assert counts.f1 == pytest.approx(2 / 7)


def test_reporting_no_criteria_is_right_when_none_are_published():
    assert metrics.score_criteria([], [], lambda x, y: 0.0, threshold=0.5).f1 == 1.0


def test_bootstrap_interval_is_repeatable_and_contains_the_mean():
    values = [0.0] * 5 + [1.0] * 15
    low, high = metrics.bootstrap_interval(values)
    assert low < 0.75 < high
    assert metrics.bootstrap_interval(values) == (low, high)


@pytest.fixture(scope="module", params=["cases.yaml", "cases-heldout.yaml"])
def golden(request, tmp_path_factory):
    folder = tmp_path_factory.mktemp("patients")
    write_patient_bundles(GOLDEN / "patients.yaml", folder)
    records = BundleRecordSource(folder)
    cases = load_cases(GOLDEN / request.param)
    return cases, {
        number: records.get(number).as_of(case.request.date_of_service).references
        for case in cases
        if (number := case.request.patient_id)
    }


def test_golden_labels_cite_real_chart_entries(golden):
    cases, references = golden
    errors = find_label_errors(cases, [], references)
    assert [error for error in errors if "no chunk matches" not in error] == []


def test_golden_labels_cite_real_policy_text(golden):
    settings = get_settings()
    documents = load_manifest(settings.manifest_path).documents
    if not all(doc.raw_path(settings.raw_dir).exists() for doc in documents):
        pytest.skip("policies are not downloaded; run `authpilot fetch`")
    pdfs = [doc for doc in documents if doc.is_pdf]
    if any(
        read_saved(doc, doc.raw_path(settings.raw_dir), settings.parsed_dir) is None for doc in pdfs
    ):
        pytest.skip("policies are not parsed; run `authpilot parse`")
    chunks = [
        chunk for doc in documents for chunk in build_chunks(doc, settings, Chunking.SECTIONS)
    ]
    assert find_label_errors(golden[0], chunks, golden[1]) == []


def test_the_two_splits_share_no_case():
    dev, heldout = (load_cases(GOLDEN / name) for name in ("cases.yaml", "cases-heldout.yaml"))
    assert not {case.id for case in dev} & {case.id for case in heldout}
    assert not {case.request.patient_id for case in dev if case.expected.criteria} & {
        case.request.patient_id for case in heldout if case.expected.criteria
    }


def test_wilson_interval_does_not_claim_certainty_from_zero_errors():
    low, high = metrics.wilson_interval(0, 30)
    assert low == 0
    assert high == pytest.approx(0.1135, abs=1e-3)
    assert metrics.wilson_interval(29, 50) == pytest.approx((0.4423, 0.7062), abs=1e-3)


def test_saved_baselines_contain_no_generated_text():
    quote = "Text quoted from a payer policy"
    answered = {
        "id": "a",
        "predicted": "required",
        "warnings": [quote],
        "result": {"criteria": [{"criterion": quote}], "retrieved": ["uhc/x@v1#1.0"]},
    }
    report = {
        "answer": {
            "summary": {"requirement_accuracy": {"value": 0.5}},
            "cases": [answered, {"id": "b", "error": quote}],
        }
    }
    saved = without_generated_text(report)
    assert quote not in str(saved)
    assert saved["answer"]["summary"] == report["answer"]["summary"]
    assert saved["answer"]["cases"] == [
        {
            "id": "a",
            "predicted": "required",
            "warnings": 1,
            "criteria_reported": 1,
            "retrieved": ["uhc/x@v1#1.0"],
        },
        {"id": "b", "failed": True},
    ]
