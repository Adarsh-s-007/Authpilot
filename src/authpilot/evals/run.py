"""Run the golden set and write a report."""

import hashlib
import json
import math
import time
from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from authpilot.evals import metrics
from authpilot.evals.dataset import GoldenCase, states_criterion
from authpilot.rag.llm import LLMOutputError
from authpilot.rag.pipeline import RAGPipeline
from authpilot.retrieval.embed import Embedder
from authpilot.schemas import CheckResult, Chunk, PARequest, RequirementStatus

RETRIEVAL_DEPTH = 10

# A criterion that quotes the policy is matched by the phrase in evals/golden/anchors.yaml. One that
# the model worded itself counts as the same criterion above this cosine similarity. No threshold
# separates those cleanly with bge-small: rewordings of one criterion scored as low as 0.77, while
# different criteria of one policy scored up to 0.85.
CRITERION_THRESHOLD = 0.75


class Checker(Protocol):
    def check(self, request: PARequest) -> CheckResult: ...


def run_retrieval(cases: list[GoldenCase], rag: RAGPipeline) -> dict:
    rows = score_retrieval(cases, rag)
    return {"summary": summarize_retrieval(rows), "cases": rows}


def score_retrieval(cases: list[GoldenCase], rag: RAGPipeline) -> list[dict]:
    """Score retrieval alone, case by case. Needs no model."""
    deep = replace(rag, retriever=replace(rag.retriever, top_k=RETRIEVAL_DEPTH))
    rows = []
    # The first query also loads the model, so keep it out of the latency figures.
    deep.retrieve(cases[0].request)
    for case in cases:
        sources = case.expected.sources
        if not sources:
            continue
        started = time.perf_counter()
        ranked = [item.chunk for item in deep.retrieve(case.request).results]
        elapsed_ms = (time.perf_counter() - started) * 1000
        on = case.request.date_of_service
        rows.append(
            {
                "id": case.id,
                "recall_at_5": metrics.recall_at_k(sources, ranked, 5),
                "mrr": metrics.reciprocal_rank(sources, ranked),
                "ndcg_at_10": metrics.ndcg_at_k(sources, ranked, 10),
                "out_of_force_in_top_5": sum(not c.policy.in_force(on) for c in ranked[:5]) / 5,
                "latency_ms": round(elapsed_ms, 1),
                "top_5": [chunk.chunk_id for chunk in ranked[:5]],
            }
        )
    return rows


def summarize_retrieval(rows: list[dict]) -> dict:
    names = ("recall_at_5", "mrr", "ndcg_at_10", "out_of_force_in_top_5")
    summary = {name: _summarize([row[name] for row in rows]) for name in names}
    for group in ("req", "crit"):
        values = [row["recall_at_5"] for row in rows if row["id"].startswith(group)]
        if values:
            summary[f"recall_at_5_{group}"] = _summarize(values)
    summary["latency_p95_ms"] = {
        "value": metrics.percentile([row["latency_ms"] for row in rows], 0.95),
        "n": len(rows),
    }
    return summary


def run_answers(
    cases: list[GoldenCase],
    checker: Checker,
    embedder: Embedder,
    anchors: dict[str, list[str]],
    chunks: Mapping[str, Chunk],
    log: Callable[[str], None] = print,
) -> dict:
    rows = score_answers(cases, checker, embedder, anchors, chunks, log)
    return {"summary": summarize_answers(rows), "cases": rows}


def score_answers(
    cases: list[GoldenCase],
    checker: Checker,
    embedder: Embedder,
    anchors: dict[str, list[str]],
    chunks: Mapping[str, Chunk],
    log: Callable[[str], None] = print,
) -> list[dict]:
    """Score full answers, case by case. `chunks` are the texts that an answer can cite, by ID."""
    similarity = criterion_similarity(embedder, anchors)
    rows = []
    for case in cases:
        gold = case.expected
        started = time.perf_counter()
        try:
            result = checker.check(case.request)
        except LLMOutputError as error:
            # An unusable answer is a failed case, not a skipped one.
            log(f"FAIL   {case.id}: {error}")
            counts = metrics.CriterionCounts(
                false_negative=sum(not c.optional for c in gold.criteria or [])
            )
            rows.append(
                {
                    "id": case.id,
                    "expected": gold.requirement,
                    "error": str(error),
                    "requirement_correct": 0.0,
                    "criteria": vars(counts),
                }
            )
            continue
        elapsed_s = time.perf_counter() - started
        predicted = result.requirement.status
        row = {
            "id": case.id,
            "expected": gold.requirement,
            "predicted": predicted,
            "requirement_correct": float(predicted is gold.requirement),
            "critical_error": metrics.is_critical_error(gold.requirement, predicted),
            "latency_s": round(elapsed_s, 2),
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "warnings": result.warnings,
            "result": result.model_dump(mode="json", exclude={"request"}),
        }
        labels = gold.criteria or []
        pairs = metrics.pair_criteria(labels, result.criteria, similarity, CRITERION_THRESHOLD)
        row["claims"] = metrics.supported_claims(gold, result, pairs, chunks)
        if gold.criteria is not None:
            counts = metrics.score_criteria(labels, result.criteria, pairs)
            row["criteria"] = vars(counts)
            row["criteria_f1"] = counts.f1
            row["verdicts"] = {
                label.text: result.criteria[pairs[i]].verdict if i in pairs else None
                for i, label in enumerate(labels)
            }
        rows.append(row)
        log(f"{'ok' if row['requirement_correct'] else 'WRONG':<6} {case.id}: {predicted}")
    return rows


def summarize_answers(rows: list[dict]) -> dict:
    """Totals from the rows alone, so that rows from several machines can be put together."""
    totals = metrics.CriterionCounts()
    for row in rows:
        totals += metrics.CriterionCounts(**row.get("criteria", {}))
    answered = [row for row in rows if "predicted" in row]
    at_risk = [r for r in answered if r["expected"] in metrics.NEEDS_AUTHORIZATION]
    summary = {
        "requirement_accuracy": _proportion([r["requirement_correct"] for r in rows]),
        "critical_error_rate": _proportion([float(r["critical_error"]) for r in at_risk]),
        "abstention_recall": _proportion(
            [r["requirement_correct"] for r in rows if r["expected"] == RequirementStatus.NOT_FOUND]
        ),
        "citation_faithfulness": _share(
            sum(row["claims"][0] for row in answered), sum(row["claims"][1] for row in answered)
        ),
        "criterion_f1": {"value": round(totals.f1, 4), **vars(totals)},
        "criteria_found": _share(totals.found, totals.expected),
        "verdict_accuracy": _share(totals.true_positive, totals.found),
        "wrongly_met_rate": _share(totals.wrongly_met, totals.found),
        "evidence_accuracy": _share(totals.evidence_right, totals.evidence_expected),
        "failed_cases": {"value": len(rows) - len(answered), "n": len(rows)},
    }
    if answered:
        summary["latency_p95_s"] = {
            "value": metrics.percentile([r["latency_s"] for r in answered], 0.95),
            "n": len(answered),
        }
        for name in ("input_tokens", "output_tokens"):
            summary[f"mean_{name}"] = {
                "value": round(metrics.mean([r[name] for r in answered])),
                "n": len(answered),
            }
    return summary


def write_report(
    path: Path, sections: dict, *, config: dict, case_files: list[Path], lock_path: Path
) -> None:
    """Record what was measured along with everything needed to reproduce it."""
    report = {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "config": config,
        "golden_set_sha256": {file.name: _sha256_text(file) for file in case_files},
        "corpus_lock_sha256": _sha256_text(lock_path),
        **sections,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def without_generated_text(report: dict) -> dict:
    """Drop the model's wording from a report so that it can be committed.

    Answers quote payer policies, which are copyrighted and contain AMA code descriptions.
    """
    if "answer" not in report:
        return report
    cases = []
    for row in report["answer"]["cases"]:
        kept = {k: v for k, v in row.items() if k not in ("result", "warnings", "error")}
        if "error" in row:
            kept |= {"failed": True, "calls": []}
        else:
            kept["calls"] = row["result"]["calls"]
            kept["warnings"] = len(row["warnings"])
            kept["criteria_reported"] = len(row["result"]["criteria"])
            kept["retrieved"] = row["result"]["retrieved"]
        cases.append(kept)
    return {**report, "answer": {**report["answer"], "cases": cases}}


def _summarize(values: list[float]) -> dict:
    if not values:
        return {"value": None, "n": 0}
    low, high = metrics.bootstrap_interval(values)
    return {
        "value": round(metrics.mean(values), 4),
        "ci95": [round(low, 4), round(high, 4)],
        "n": len(values),
    }


def _proportion(values: list[float]) -> dict:
    return _share(round(sum(values)), len(values))


def _share(count: int, total: int) -> dict:
    if not total:
        return {"value": None, "n": 0}
    low, high = metrics.wilson_interval(count, total)
    return {
        "value": round(count / total, 4),
        "ci95": [round(low, 4), round(high, 4)],
        "n": total,
    }


def _sha256_text(path: Path) -> str:
    # Read as text so that Windows and Linux line endings give the same hash.
    return hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()


def criterion_similarity(
    embedder: Embedder, anchors: dict[str, list[str]]
) -> Callable[[str, str], float]:
    """How sure it is that a reported criterion is the one that a label describes."""
    cache: dict[str, list[float]] = {}

    def vector(text: str) -> list[float]:
        if text not in cache:
            cache[text] = embedder.embed_documents([text])[0]
        return cache[text]

    def compare(label: str, reported: str) -> float:
        if states_criterion(reported, anchors.get(label, [])):
            return 1.0
        x, y = vector(label), vector(reported)
        dot = sum(i * j for i, j in zip(x, y, strict=True))
        return dot / (math.hypot(*x) * math.hypot(*y))

    return compare
