"""Metric functions. Pure Python, so the arithmetic is easy to test."""

import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from authpilot.evals.dataset import Expected, GoldCriterion, Source, states
from authpilot.schemas import CheckResult, Chunk, CriterionResult, RequirementStatus, Verdict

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


def pair_criteria(
    gold: Sequence[GoldCriterion],
    predicted: Sequence[CriterionResult],
    similarity: Callable[[str, str], float],
    threshold: float,
) -> dict[int, int]:
    """Positions of the labels and of the reported criteria that say the same, best match first."""
    pairs = sorted(
        (
            (similarity(g.text, p.criterion), gi, pi)
            for gi, g in enumerate(gold)
            for pi, p in enumerate(predicted)
        ),
        reverse=True,
    )
    matched: dict[int, int] = {}
    for score, gi, pi in pairs:
        if score >= threshold and gi not in matched and pi not in matched.values():
            matched[gi] = pi
    return matched


def score_criteria(
    gold: Sequence[GoldCriterion],
    predicted: Sequence[CriterionResult],
    pairs: Mapping[int, int],
) -> CriterionCounts:
    """Compare the verdicts of paired criteria.

    A pair counts only if the verdicts agree. Optional gold criteria are never scored, whether or
    not the model reported them.
    """
    counts = CriterionCounts(false_positive=len(predicted) - len(pairs))
    for gi, criterion in enumerate(gold):
        if criterion.optional:
            continue
        counts.expected += 1
        pi = pairs.get(gi)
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


def supported_claims(
    expected: Expected,
    result: CheckResult,
    pairs: Mapping[int, int],
    chunks: Mapping[str, Chunk],
) -> tuple[int, int]:
    """How many claims of an answer rest on what they cite, and how many claims it makes.

    The answer about authorization needs a source that the label names. A criterion must stand in
    the section that it cites. A verdict that says what the chart shows needs a chart entry, and one
    that the label names, if there is a label. Whether the explanation in words follows from its
    source is not checked: that takes a person or a judge model.
    """
    sections: dict[str, str] = {}
    for chunk in chunks.values():
        sections[chunk.section_id] = f"{sections.get(chunk.section_id, '')}\n{chunk.text}"

    def cited(citations) -> list[Chunk]:
        return [chunks[c.chunk_id] for c in citations if c.chunk_id in chunks]

    claims = []
    if result.requirement.status is not RequirementStatus.NOT_FOUND:
        found = cited(result.requirement.citations)
        claims.append(any(source.matches(chunk) for source in expected.sources for chunk in found))
    labels = {pi: (expected.criteria or [])[gi] for gi, pi in pairs.items()}
    for number, criterion in enumerate(result.criteria):
        texts = [sections[chunk.section_id] for chunk in cited(criterion.citations)]
        holds = any(states(text, criterion.criterion) for text in texts)
        if criterion.verdict is not Verdict.MISSING_EVIDENCE:
            holds &= bool(criterion.evidence)
            if number in labels and labels[number].evidence:
                holds &= bool(set(labels[number].evidence) & set(criterion.evidence))
        claims.append(holds)
    return sum(claims), len(claims)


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


def share(count: int, total: int) -> dict:
    """A share with its 95% confidence interval, as the reports show it."""
    if not total:
        return {"value": None, "n": 0}
    low, high = wilson_interval(count, total)
    return {
        "value": round(count / total, 4),
        "ci95": [round(low, 4), round(high, 4)],
        "n": total,
    }


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]
