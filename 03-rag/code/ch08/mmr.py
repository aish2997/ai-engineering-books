"""Maximal marginal relevance: pick results that are relevant and not copies of each other."""

from __future__ import annotations

from typing import Sequence

from common import Vector
from ragkit import Hit


def dot(a: Vector, b: Vector) -> float:
    return sum(x * y for x, y in zip(a, b))


def mmr(query: Vector, hits: Sequence[Hit], vectors: dict[str, Vector], k: int = 5, lam: float = 0.8) -> list[Hit]:
    """Greedy MMR over a candidate list.

    Each step takes the candidate with the highest
        lam * (similarity to the query) - (1 - lam) * (similarity to the closest result already picked).
    Both similarities are cosines of unit-length vectors, so they are on the
    same scale and can be subtracted. lam=1 is the plain ranking by
    similarity to the query; lower values push harder for variety.
    """
    pool = list(hits)
    picked: list[Hit] = []
    while pool and len(picked) < k:
        def value(h: Hit) -> float:
            closest = max((dot(vectors[h.chunk.id], vectors[p.chunk.id]) for p in picked), default=0.0)
            return lam * dot(query, vectors[h.chunk.id]) - (1 - lam) * closest
        best = max(pool, key=value)  # max() returns the first of equals, so ties keep rank order
        picked.append(best)
        pool.remove(best)
    return picked
