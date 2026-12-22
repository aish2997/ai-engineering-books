"""A real HNSW index (hnswlib) on the same vectors: recall against ef_search.

Run from the code/ folder:  python -m ch04.hnsw_real
Recall figures repeat from run to run; the millisecond figures depend on the machine.
"""

from __future__ import annotations

import time

import hnswlib
import numpy as np

from ch04.data import make_filings
from ch04.ivf import exact_search, recall


def build(vectors: np.ndarray, m: int, ef_construction: int) -> hnswlib.Index:
    index = hnswlib.Index(space="ip", dim=vectors.shape[1])  # inner product; our vectors have length 1
    index.init_index(max_elements=len(vectors), M=m, ef_construction=ef_construction, random_seed=100)
    index.add_items(vectors, np.arange(len(vectors)), num_threads=1)  # one thread, so the graph is repeatable
    return index


def measure(index: hnswlib.Index, queries: np.ndarray, truth: list[np.ndarray], ef: int, k: int) -> tuple[float, float]:
    index.set_ef(ef)
    started = time.perf_counter()
    labels, _ = index.knn_query(queries, k=k, num_threads=1)
    ms = 1000 * (time.perf_counter() - started) / len(queries)
    return sum(recall(found, t) for found, t in zip(labels, truth)) / len(truth), ms


def main() -> None:
    data = make_filings()
    k = 10
    started = time.perf_counter()
    truth = [exact_search(data.vectors, q, k) for q in data.queries]
    exact_ms = 1000 * (time.perf_counter() - started) / len(data.queries)
    print(f"{len(data.vectors):,} vectors, k={k}; exact search with numpy: {exact_ms:.2f} ms per query\n")

    for m, ef_construction in ((16, 200), (4, 200), (16, 10)):
        index = build(data.vectors, m, ef_construction)
        print(f"M={m}, ef_construction={ef_construction}")
        print(f"  {'ef_search':>9s} {'recall@10':>10s} {'ms per query':>13s}")
        for ef in (10, 20, 40, 80, 160, 320):
            r, ms = measure(index, data.queries, truth, ef, k)
            print(f"  {ef:9d} {r:10.3f} {ms:13.3f}")


if __name__ == "__main__":
    main()
