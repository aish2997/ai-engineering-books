"""Retrieval: keyword and vector search, fused, always inside the caller's scope.

`Retriever` has no method that searches without a `Caller`. Both searches go
through `_scoped`, which is the only place a tenant rule or a metadata filter
is applied.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from ragkit import BM25Index, Chunk, Hit, VectorIndex

from .ingest import Store
from .tenancy import Caller, visible

RRF_K = 60


@dataclass(frozen=True)
class Filters:
    ticker: str | None = None
    year: int | None = None
    quarter: str | None = None

    def match(self, chunk: Chunk) -> bool:
        m = chunk.meta
        return ((self.ticker is None or m["ticker"] == self.ticker)
                and (self.year is None or m["year"] == self.year)
                and (self.quarter is None or m["quarter"] == self.quarter))

    def __str__(self) -> str:
        parts = [f"{k}={v}" for k, v in vars(self).items() if v is not None]
        return ", ".join(parts) or "none"


def rrf(rankings: Sequence[Sequence[Hit]], k: int = RRF_K) -> list[Hit]:
    """Reciprocal rank fusion: each list gives a chunk 1 / (k + its rank)."""
    scores: dict[str, float] = {}
    by_id: dict[str, Chunk] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            scores[hit.chunk.id] = scores.get(hit.chunk.id, 0.0) + 1.0 / (k + rank)
            by_id[hit.chunk.id] = hit.chunk
    return [Hit(by_id[cid], score) for cid, score in sorted(scores.items(), key=lambda item: -item[1])]


class Retriever:
    def __init__(self, store: Store) -> None:
        chunks = list(store.chunks.values())
        self.size = len(chunks)
        self._bm25 = BM25Index(chunks)
        self._vector = VectorIndex(chunks, store.embedder)

    def _scoped(self, index: BM25Index | VectorIndex, caller: Caller, query: str, filters: Filters, k: int) -> list[Hit]:
        # Score everything, keep what the caller may see and the filters allow,
        # then cut to k. Exact at this size; at scale the same two conditions
        # go inside the index query (chapters 4 and 14).
        hits = index.search(query, k=self.size)
        return [h for h in hits if visible(caller, h.chunk) and filters.match(h.chunk)][:k]

    def count(self, caller: Caller, filters: Filters) -> int:
        return sum(1 for c in self._bm25.chunks if visible(caller, c) and filters.match(c))

    def keyword(self, caller: Caller, query: str, filters: Filters = Filters(), k: int = 5) -> list[Hit]:
        return self._scoped(self._bm25, caller, query, filters, k)

    def hybrid(self, caller: Caller, query: str, filters: Filters = Filters(), k: int = 5, depth: int = 20) -> list[Hit]:
        lists = [self._scoped(index, caller, query, filters, depth) for index in (self._bm25, self._vector)]
        return rrf(lists)[:k]
