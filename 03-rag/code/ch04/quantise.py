"""Quantisation by hand: store each vector in fewer bytes, and measure what it costs.

Run from the code/ folder:  python -m ch04.quantise
"""

from __future__ import annotations

import numpy as np

from ch04.data import make_filings
from ch04.ivf import exact_search, kmeans, nearest_centroid, recall

K, RESCORE = 10, 40


def rescore(vectors: np.ndarray, query: np.ndarray, candidates: np.ndarray, k: int) -> np.ndarray:
    """Re-rank a shortlist with the full-precision vectors."""
    return candidates[np.argsort(-(vectors[candidates] @ query))[:k]]


def scalar_quantise(vectors: np.ndarray) -> tuple[np.ndarray, float, float]:
    """One byte per dimension: map [low, high] onto 0..255."""
    low, high = float(vectors.min()), float(vectors.max())
    codes = np.round((vectors - low) / (high - low) * 255).astype(np.uint8)
    return codes, low, high


def binary_quantise(vectors: np.ndarray) -> np.ndarray:
    """One bit per dimension: is the value above zero?"""
    return np.packbits(vectors > 0, axis=1)


def hamming_top(codes: np.ndarray, query_code: np.ndarray, n: int) -> np.ndarray:
    """The n codes that differ from the query's in the fewest bits."""
    differing = np.unpackbits(codes ^ query_code, axis=1).sum(axis=1)
    return np.argsort(differing, kind="stable")[:n]


class ProductQuantiser:
    """Split each vector into `m` parts; store, for each part, the id of its nearest of 256 centroids."""

    def __init__(self, vectors: np.ndarray, m: int, seed: int = 0) -> None:
        self.parts = np.split(np.arange(vectors.shape[1]), m)
        self.codebooks = [kmeans(vectors[:, p], 256, iterations=8, seed=seed + i) for i, p in enumerate(self.parts)]
        self.codes = np.stack(
            [nearest_centroid(vectors[:, p], book) for p, book in zip(self.parts, self.codebooks)], axis=1
        ).astype(np.uint8)

    def top(self, query: np.ndarray, n: int) -> np.ndarray:
        """Score every stored code from m small lookup tables, without rebuilding the vectors."""
        tables = [book @ query[p] for p, book in zip(self.parts, self.codebooks)]  # m tables of 256 scores
        scores = sum(table[self.codes[:, i]] for i, table in enumerate(tables))
        return np.argsort(-scores)[:n]


def main() -> None:
    data = make_filings()
    vectors, queries = data.vectors, data.queries
    dim = vectors.shape[1]
    truth = [exact_search(vectors, q, K) for q in queries]

    def report(name: str, bytes_per_vector: int, shortlists: list[np.ndarray]) -> None:
        direct = sum(recall(s[:K], t) for s, t in zip(shortlists, truth)) / len(truth)
        rescored = sum(recall(rescore(vectors, q, s, K), t) for q, s, t in zip(queries, shortlists, truth)) / len(truth)
        per_million = bytes_per_vector * 1_000_000 / 1e6
        print(f"{name:28s} {bytes_per_vector:6d} {per_million:9.0f} MB {direct:10.3f} {rescored:12.3f}")

    print(f"{len(vectors):,} vectors, {dim} dimensions, recall@{K} against exact search on the float vectors\n")
    print(f"{'storage':28s} {'bytes':>6s} {'per million':>12s} {'recall@10':>10s} {'rescored 40':>12s}")
    report("float32 (no quantisation)", dim * 4, [exact_search(vectors, q, RESCORE) for q in queries])

    codes, low, high = scalar_quantise(vectors)
    approx = codes.astype(np.float32) / 255 * (high - low) + low
    report("scalar, 1 byte a dimension", dim, [exact_search(approx, q, RESCORE) for q in queries])

    for m in (32, 16):
        pq = ProductQuantiser(vectors, m)
        report(f"product, {m} parts", m, [pq.top(q, RESCORE) for q in queries])

    bits = binary_quantise(vectors)
    query_bits = binary_quantise(queries)
    report("binary, 1 bit a dimension", dim // 8, [hamming_top(bits, qb, RESCORE) for qb in query_bits])


if __name__ == "__main__":
    main()
