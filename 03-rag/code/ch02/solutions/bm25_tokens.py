"""BM25 over any token lists, so the exercises can change how text becomes terms."""

from __future__ import annotations

from collections import Counter
from typing import Sequence

from ..search import idf_bm25, tf_part


class TokenBM25:
    def __init__(self, docs: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.counts = [Counter(doc) for doc in docs]
        self.lengths = [len(doc) for doc in docs]
        self.avg_length = sum(self.lengths) / max(len(self.lengths), 1)
        self.df: Counter[str] = Counter()
        for counts in self.counts:
            self.df.update(counts.keys())

    def scores(self, query: Sequence[str]) -> list[float]:
        n = len(self.counts)
        out = []
        for counts, length in zip(self.counts, self.lengths):
            out.append(sum(
                idf_bm25(n, self.df[t]) * tf_part(counts[t], length, self.avg_length, self.k1, self.b)
                for t in query if counts.get(t)
            ))
        return out
