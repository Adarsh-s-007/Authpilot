"""Measure what each step adds, one rung at a time: for the search, and for full answers."""

from collections.abc import Callable
from dataclasses import dataclass, replace

from authpilot.config import Chunking
from authpilot.evals.dataset import GoldenCase
from authpilot.evals.run import Checker, run_retrieval
from authpilot.rag.pipeline import RAGPipeline
from authpilot.retrieval.retriever import Stages
from authpilot.retrieval.store import PolicyIndex

NOTHING = Stages(
    filter_in_force=False, code_lookup=False, hybrid=False, rerank=False, rewrite=False
)
EVERYTHING = Stages()


@dataclass(frozen=True)
class Rung:
    name: str
    chunking: Chunking
    stages: Stages


def _ladder() -> list[Rung]:
    rungs = [Rung("Dense search over fixed windows", Chunking.WINDOWS, NOTHING)]
    stages = replace(NOTHING, filter_in_force=True)
    rungs.append(Rung("+ payer and date filter (Phase 1 baseline)", Chunking.WINDOWS, stages))
    rungs.append(Rung("+ section chunks", Chunking.SECTIONS, stages))
    for name, stage in (
        ("+ hybrid search", "hybrid"),
        ("+ reranker", "rerank"),
        ("+ query rewriting", "rewrite"),
        ("+ code lookup", "code_lookup"),
    ):
        stages = replace(stages, **{stage: True})
        rungs.append(Rung(name, Chunking.SECTIONS, stages))
    return rungs


LADDER = _ladder()
# A stage can look useless on the ladder because a later one covers for it, or the reverse.
LEAVE_ONE_OUT = [
    Rung(f"All except {name}", Chunking.SECTIONS, replace(EVERYTHING, **{stage: False}))
    for name, stage in (
        ("hybrid search", "hybrid"),
        ("the reranker", "rerank"),
        ("query rewriting", "rewrite"),
        ("code lookup", "code_lookup"),
    )
]


def run_ablation(
    cases: list[GoldenCase],
    rag: RAGPipeline,
    indexes: dict[Chunking, PolicyIndex],
    log: Callable[[str], None] = print,
) -> list[dict]:
    rows = []
    for rung in [*LADDER, *LEAVE_ONE_OUT]:
        retriever = replace(rag.retriever, index=indexes[rung.chunking], stages=rung.stages)
        section = run_retrieval(cases, replace(rag, retriever=retriever))
        rows.append({"name": rung.name, "chunking": rung.chunking.value, **section})
        log(f"done   {rung.name}: recall@5 {section['summary']['recall_at_5']['value']:.2f}")
    return rows


SIMPLE = "Simple RAG"


def answer_ladder(rag: RAGPipeline, windows: PolicyIndex, agent: Checker) -> dict[str, Checker]:
    """From simple RAG to the agent. All use the same model, so a gain is due to the step."""
    simple = replace(rag.retriever, index=windows, stages=LADDER[1].stages)
    return {
        SIMPLE: replace(rag, retriever=simple),
        "+ better search": rag,
        "+ agent": agent,
    }


def to_markdown(rows: list[dict]) -> str:
    columns = (
        ("Recall@5", "recall_at_5"),
        ("Requirement cases", "recall_at_5_req"),
        ("Criteria cases", "recall_at_5_crit"),
        ("MRR", "mrr"),
        ("nDCG@10", "ndcg_at_10"),
    )
    lines = [
        "| Retrieval | " + " | ".join(name for name, _ in columns) + " | p95 |",
        "|---|" + "---:|" * (len(columns) + 1),
    ]
    for row in rows:
        summary = row["summary"]
        cells = []
        for _, key in columns:
            result = summary[key]
            low, high = result["ci95"]
            interval = f" ({low:.2f}–{high:.2f})" if key == "recall_at_5" else ""
            cells.append(f"{result['value']:.2f}{interval}")
        p95 = summary["latency_p95_ms"]["value"] / 1000
        lines.append(f"| {row['name']} | " + " | ".join(cells) + f" | {p95:.2f} s |")
    return "\n".join(lines)
