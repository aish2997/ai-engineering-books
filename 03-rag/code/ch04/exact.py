"""Exact search: compare the query with every vector. Time it as the corpus grows.

Run from the code/ folder:  python -m ch04.exact
Timings depend on the machine; the pattern (time grows in step with size) does not.
"""

from __future__ import annotations

import time

import numpy as np

DIM = 384  # the size of the small models in chapter 3


def unit_vectors(n: int, seed: int = 0) -> np.ndarray:
    x = np.random.default_rng(seed).normal(size=(n, DIM)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def search_python(vectors: list[list[float]], q: list[float], k: int = 5) -> list[int]:
    """The loop inside the shared VectorIndex.search."""
    scored = [(sum(x * y for x, y in zip(q, v)), i) for i, v in enumerate(vectors)]
    return [i for _, i in sorted(scored, reverse=True)[:k]]


def search_numpy(vectors: np.ndarray, q: np.ndarray, k: int = 5) -> np.ndarray:
    scores = vectors @ q
    top = np.argpartition(-scores, k)[:k]  # the k best, unordered, without a full sort
    return top[np.argsort(-scores[top])]


def ms_per_query(fn, vectors, queries) -> float:
    started = time.perf_counter()
    for q in queries:
        fn(vectors, q)
    return 1000 * (time.perf_counter() - started) / len(queries)


def main() -> None:
    queries = unit_vectors(5, seed=1)
    print(f"{DIM} dimensions, top 5, one query at a time\n")
    print(f"{'vectors':>10s} {'pure Python':>14s} {'numpy':>12s} {'memory':>10s}")
    for n in (1_000, 8_000, 100_000, 400_000):
        vectors = unit_vectors(n)
        python_ms = ms_per_query(search_python, vectors.tolist(), queries.tolist()) if n <= 8_000 else None
        numpy_ms = ms_per_query(search_numpy, vectors, queries)
        python_cell = f"{python_ms:11.0f} ms" if python_ms else f"{'-':>14s}"
        print(f"{n:10,d} {python_cell} {numpy_ms:9.2f} ms {vectors.nbytes / 1e6:7.0f} MB")


if __name__ == "__main__":
    main()
