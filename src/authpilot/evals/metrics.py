"""Metric functions. Pure Python, so the arithmetic is easy to test."""

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from authpilot.evals.dataset import GoldCriterion, Source
from authpilot.schemas import Chunk, CriterionResult, RequirementStatus, Verdict

NEEDS_AUTHORIZATION = {RequirementStatus.REQUIRED, RequirementStatus.CONDITIONAL}


def recall_at_k(sources: Sequence[Source], ranked: Sequence[Chunk], k: int) -> float:
    """Share of the gold sources that appear in the top k chunks."""
    found = sum(any(source.matches(chunk) for chunk in ranked[:k]) for source in sources)
    return found / len(sources)


def reciprocal_rank(sources: Sequence[Source], ranked: Sequence[Chunk]) -> float:
    for rank, chunk in enumerate(ranked, start=1):
        if any(source.matches(chunk) for source in sources):
            return 1 / rank
    return 0.0


def ndcg_at_k(sources: Sequence[Source], ranked: Sequence[Chunk], k: int) -> float:
    """Gain is the number of gold sources a chunk covers that no earlier chunk covered."""
    remaining = list(sources)
    dcg = 0.0
    for rank, chunk in enumerate(ranked[:k], start=1):
        missed = [source for source in remaining if not source.matches(chunk)]
        dcg += (len(remaining) - len(missed)) / math.log2(rank + 1)
        remaining = missed
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(sources), k) + 1))
    # One chunk can cover several sources, which beats the one-per-rank ideal.
    return min(1.0, dcg / ideal)


def is_critical_error(expected: RequirementStatus, predicted: RequirementStatus) -> bool:
    """Telling staff that no authorization is needed when it is, or might be."""
    return expected in NEEDS_AUTHORIZATION and predicted is RequirementStatus.NOT_REQUIRED


@dataclass
class CriterionCounts:
    true_positive: int = 0
    false_positive: int = 0
    false_negative: int = 0
    # The same answers from other angles, because F1 mixes missed and misjudged criteria.
    expected: int = 0
    found: int = 0  # whatever the verdict
    wrongly_met: int = 0  # reported as met when it is not: the error that misleads staff
    evidence_expected: int = 0  # right verdicts whose label names the entries that show it
    evidence_right: int = 0  # and that cite at least one of them

    def __add__(self, other: "CriterionCounts") -> "CriterionCounts":
        return CriterionCounts(
            **{name: count + getattr(other, name) for name, count in vars(self).items()}
        )

    @property
    def f1(self) -> float:
        errors = self.false_positive + self.false_negative
        total = 2 * self.true_positive + errors
        return 2 * self.true_positive / total if total else 1.0


def score_criteria(
    gold: Sequence[GoldCriterion],
    predicted: Sequence[CriterionResult],
    similarity: Callable[[str, str], float],
    threshold: float,
) -> CriterionCounts:
    """Pair criteria one to one by wording, best match first, then compare verdicts.

    A pair counts only if the verdicts agree. Optional gold criteria are never scored, whether or
    not the model reported them.
    """
    pairs = sorted(
        (
            (similarity(g.text, p.criterion), gi, pi)
            for gi, g in enumerate(gold)
            for pi, p in enumerate(predicted)
        ),
        reverse=True,
    )
    matched_gold: dict[int, int] = {}
    matched_predicted: set[int] = set()
    for score, gi, pi in pairs:
        if score >= threshold and gi not in matched_gold and pi not in matched_predicted:
            matched_gold[gi] = pi
            matched_predicted.add(pi)

    counts = CriterionCounts(false_positive=len(predicted) - len(matched_predicted))
    for gi, criterion in enumerate(gold):
        if criterion.optional:
            continue
        counts.expected += 1
        pi = matched_gold.get(gi)
        if pi is None:
            counts.false_negative += 1
            continue
        counts.found += 1
        answer = predicted[pi]
        if answer.verdict is criterion.verdict:
            counts.true_positive += 1
            if criterion.evidence:
                counts.evidence_expected += 1
                counts.evidence_right += bool(set(criterion.evidence) & set(answer.evidence))
        else:
            counts.false_positive += 1
            counts.false_negative += 1
            counts.wrongly_met += answer.verdict is Verdict.MET
    return counts


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def bootstrap_interval(
    values: Sequence[float], rounds: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """95% confidence interval for the mean, resampling whole cases."""
    rng = random.Random(seed)
    means = sorted(mean(rng.choices(values, k=len(values))) for _ in range(rounds))
    return means[int(0.025 * rounds)], means[int(0.975 * rounds) - 1]


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for a proportion.

    Unlike the bootstrap it stays honest at 0% and 100%: no errors in 30 cases still allows a true
    rate of about 11%.
    """
    p = successes / n
    scale = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / scale
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / scale
    return max(0.0, centre - half), min(1.0, centre + half)


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]
