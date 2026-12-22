"""A metadata filter with an ANN index: post-filtering, pre-filtering, filtering inside the index.

Run from the code/ folder:  python -m ch04.filtering
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from ch04.data import Filings, make_filings
from ch04.ivf import IVFIndex, recall

K, NPROBE = 5, 8
Search = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, int]]  # (query, mask) -> (ids, comparisons)


def pre_filter(data: Filings) -> Search:
    """Apply the filter first, then exact search over the rows that pass."""

    def search(query: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, int]:
        allowed = np.flatnonzero(mask)
        scores = data.vectors[allowed] @ query
        return allowed[np.argsort(-scores)[:K]], len(allowed)

    return search


def post_filter(index: IVFIndex, fetch: int) -> Search:
    """ANN search for the top `fetch`, then drop the rows that fail the filter."""

    def search(query: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, int]:
        ids, comparisons = index.search(query, k=fetch, nprobe=NPROBE)
        return ids[mask[ids]][:K], comparisons

    return search


def in_index_filter(index: IVFIndex, iterative: bool) -> Search:
    """Check the filter while scanning the probed lists. Optionally keep probing until k rows pass."""

    def search(query: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, int]:
        order = np.argsort(((index.centroids - query) ** 2).sum(axis=1))
        kept: list[np.ndarray] = []
        comparisons = len(index.centroids)
        for n, c in enumerate(order, start=1):
            members = index.lists[c]
            passing = members[mask[members]]  # a cheap metadata check, not a vector comparison
            kept.append(passing)
            comparisons += len(passing)
            if n >= NPROBE and (not iterative or sum(len(p) for p in kept) >= K):
                break
        candidates = np.concatenate(kept)
        scores = index.vectors[candidates] @ query
        return candidates[np.argsort(-scores)[:K]], comparisons

    return search


def run(name: str, search: Search, data: Filings, masks: list[np.ndarray], truth: list[np.ndarray]) -> None:
    results = [search(q, m) for q, m in zip(data.queries, masks)]
    returned = sum(len(ids) for ids, _ in results) / len(results)
    full = sum(len(ids) == K for ids, _ in results) / len(results)
    avg_recall = sum(recall(ids, t) for (ids, _), t in zip(results, truth)) / len(results)
    comparisons = sum(c for _, c in results) / len(results)
    print(f"  {name:34s} {returned:8.2f} {full:10.0%} {avg_recall:9.2f} {comparisons:12,.0f}")


def main() -> None:
    data = make_filings()
    index = IVFIndex(data.vectors, n_lists=90)
    rng = np.random.default_rng(7)
    # Each query gets a filter: one company and one year, or one year only.
    companies = rng.integers(0, 100, size=len(data.queries))
    years = rng.choice((2022, 2023, 2024, 2025), size=len(data.queries))
    filters = {
        "company and year": [(data.company == c) & (data.year == y) for c, y in zip(companies, years)],
        "year only": [data.year == y for y in years],
    }
    exact = pre_filter(data)
    for name, masks in filters.items():
        truth = [exact(q, m)[0] for q, m in zip(data.queries, masks)]
        matching = sum(int(m.sum()) for m in masks) / len(masks)
        print(f"filter: {name} (on average {matching:,.0f} of {len(data.vectors):,} rows pass, {matching / len(data.vectors):.2%})")
        print(f"  {'strategy':34s} {'returned':>8s} {'full top 5':>10s} {'recall@5':>9s} {'comparisons':>12s}")
        run("post-filter, fetch 5", post_filter(index, 5), data, masks, truth)
        run("post-filter, fetch 50", post_filter(index, 50), data, masks, truth)
        run("post-filter, fetch 500", post_filter(index, 500), data, masks, truth)
        run("pre-filter, then exact", exact, data, masks, truth)
        run(f"filter inside the index, nprobe {NPROBE}", in_index_filter(index, iterative=False), data, masks, truth)
        run("filter inside, probe until 5 pass", in_index_filter(index, iterative=True), data, masks, truth)
        print()


if __name__ == "__main__":
    main()
