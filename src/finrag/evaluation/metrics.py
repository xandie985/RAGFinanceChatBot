"""Retrieval and answer metrics. Pure functions, so each one is unit tested."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

import numpy as np

from finrag.evaluation.dataset import GoldenQuestion, contains_value, squash
from finrag.schema import Chunk


def groups_covered(question: GoldenQuestion, chunk: Chunk) -> set[int]:
    """Which evidence groups this chunk satisfies.

    Being on the right page is not enough: the chunk must also hold the quoted evidence or an
    accepted answer value, because the language model only sees the chunk.
    """
    text = squash(chunk.text)
    values = [value for group in question.answer_values for value in group]
    return {
        number
        for number, group in enumerate(question.evidence)
        for item in group
        if (item.source, item.page) == (chunk.source, chunk.page)
        and (
            squash(item.quote) in text or any(contains_value(chunk.text, value) for value in values)
        )
    }


def retrieval_scores(question: GoldenQuestion, chunks: Sequence[Chunk]) -> dict[str, float]:
    """Recall, all-evidence-found, reciprocal rank and nDCG for one ranked list."""
    total = len(question.evidence)
    found: set[int] = set()
    first_rank = 0
    dcg = 0.0
    for rank, chunk in enumerate(chunks, start=1):
        new = groups_covered(question, chunk) - found
        if new:
            first_rank = first_rank or rank
            dcg += len(new) / math.log2(rank + 1)
            found |= new
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(total, len(chunks)) + 1))
    return {
        "recall": len(found) / total,
        "complete": float(len(found) == total),
        "mrr": 1 / first_rank if first_rank else 0.0,
        "ndcg": min(dcg / ideal, 1.0) if ideal else 0.0,
    }


def answer_is_correct(question: GoldenQuestion, answer: str, abstained: bool) -> bool:
    """Every value group must appear; for unanswerable questions, abstaining is correct."""
    if question.type == "unanswerable":
        return abstained
    return not abstained and all(
        any(contains_value(answer, form) for value in group for form in _written_forms(value))
        for group in question.answer_values
    )


def _written_forms(value: str) -> list[str]:
    """``33,088`` in a table of millions may also be written ``33.088 billion``."""
    if re.fullmatch(r"\d{1,3},\d{3}", value):
        return [value, f"{value.replace(',', '.')} billion"]
    return [value]


def bootstrap_difference(
    baseline: Sequence[float], variant: Sequence[float], samples: int = 10_000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean paired difference with a 95% percentile bootstrap interval over questions."""
    differences = np.asarray(variant, dtype=float) - np.asarray(baseline, dtype=float)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(differences), size=(samples, len(differences)))
    low, high = np.percentile(differences[picks].mean(axis=1), [2.5, 97.5])
    return float(differences.mean()), float(low), float(high)


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a proportion; behaves sensibly for small samples and for 0% or 100%."""
    if total == 0:
        return 0.0, 1.0
    p = successes / total
    centre = p + z * z / (2 * total)
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    scale = 1 + z * z / total
    return (centre - margin) / scale, (centre + margin) / scale
