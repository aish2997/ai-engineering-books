"""Hybrid search: merge a keyword ranking and a vector ranking.

Two ways to merge: reciprocal rank fusion, which looks only at positions,
and weighted fusion, which rescales the scores and mixes them.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Protocol, Sequence

from ragkit import Chunk, Hit


class Index(Protocol):
    def search(self, query: str, k: int = 5) -> list[Hit]: ...


def rrf(rankings: Sequence[Sequence[Hit]], k: int = 60, weights: Sequence[float] | None = None) -> list[Hit]:
    """Reciprocal rank fusion: each list gives a chunk 1 / (k + its rank); sum over lists."""
    weights = weights or [1.0] * len(rankings)
    score: dict[str, float] = defaultdict(float)
    chunk: dict[str, Chunk] = {}
    for weight, ranking in zip(weights, rankings):
        for rank, hit in enumerate(ranking, start=1):
            score[hit.chunk.id] += weight / (k + rank)
            chunk[hit.chunk.id] = hit.chunk
    return [Hit(chunk[cid], s) for cid, s in sorted(score.items(), key=lambda item: -item[1])]


def min_max(hits: Sequence[Hit]) -> dict[str, float]:
    """Rescale one list's scores to 0..1: the best hit gets 1, the worst 0."""
    if not hits:
        return {}
    low, high = min(h.score for h in hits), max(h.score for h in hits)
    return {h.chunk.id: (h.score - low) / ((high - low) or 1.0) for h in hits}


def weighted(keyword: Sequence[Hit], vector: Sequence[Hit], alpha: float = 0.5) -> list[Hit]:
    """Weighted fusion: alpha * keyword score + (1 - alpha) * vector score, after rescaling.

    A chunk missing from one list gets 0 from that list.
    """
    kw, vec = min_max(keyword), min_max(vector)
    chunk = {h.chunk.id: h.chunk for h in [*keyword, *vector]}
    mixed = {cid: alpha * kw.get(cid, 0.0) + (1 - alpha) * vec.get(cid, 0.0) for cid in chunk}
    return [Hit(chunk[cid], s) for cid, s in sorted(mixed.items(), key=lambda item: -item[1])]


class HybridIndex:
    """Runs both searches to `depth` and fuses them. `alpha=None` means RRF."""

    def __init__(self, keyword: Index, vector: Index, depth: int = 50, alpha: float | None = None, rrf_k: int = 60) -> None:
        self.keyword, self.vector = keyword, vector
        self.depth, self.alpha, self.rrf_k = depth, alpha, rrf_k

    def search(self, query: str, k: int = 5) -> list[Hit]:
        kw = self.keyword.search(query, k=self.depth)
        vec = self.vector.search(query, k=self.depth)
        fused = rrf([kw, vec], k=self.rrf_k) if self.alpha is None else weighted(kw, vec, self.alpha)
        return fused[:k]
