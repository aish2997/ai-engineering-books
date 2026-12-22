"""Retrieval metrics written from scratch.

Every function takes `ranked`, the chunk ids a retriever returned in order
(best first), and the labels for one question. Binary metrics take
`relevant`, a set of ids. nDCG takes `grades`, a dict of id -> grade, where
a higher grade means more relevant and a missing id means grade 0.
"""

from __future__ import annotations

import math


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """Of the chunks that should be found, what fraction is in the top k."""
    if not relevant:
        raise ValueError("recall is undefined when nothing is relevant")
    return len(set(ranked[:k]) & relevant) / len(relevant)


def precision_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """Of the top k slots, what fraction holds a relevant chunk."""
    return len(set(ranked[:k]) & relevant) / k


def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    """1 / position of the first relevant chunk, or 0 if none was returned."""
    for position, chunk_id in enumerate(ranked, start=1):
        if chunk_id in relevant:
            return 1.0 / position
    return 0.0


def dcg_at_k(gains: list[float], k: int) -> float:
    """Discounted cumulative gain: each gain is divided by log2(position + 1)."""
    return sum(g / math.log2(pos + 1) for pos, g in enumerate(gains[:k], start=1))


def ndcg_at_k(ranked: list[str], grades: dict[str, int], k: int) -> float:
    """DCG of this ranking divided by the DCG of the best possible ranking."""
    actual = dcg_at_k([grades.get(c, 0) for c in ranked], k)
    ideal = dcg_at_k(sorted(grades.values(), reverse=True), k)
    return actual / ideal if ideal else 0.0


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")
