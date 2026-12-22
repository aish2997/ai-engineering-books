"""Exercise 1: how the number of lists changes the nprobe you need.

Run from the code/ folder:  python -m ch04.solutions.ex1_nlist
"""

from __future__ import annotations

from ch04.data import make_filings
from ch04.ivf import IVFIndex, exact_search, recall

TARGET, K = 0.95, 10

if __name__ == "__main__":
    data = make_filings()
    truth = [exact_search(data.vectors, q, K) for q in data.queries]
    print(f"smallest nprobe that reaches recall@{K} of {TARGET}")
    print(f"{'lists':>6s} {'nprobe':>7s} {'recall':>7s} {'comparisons':>12s} {'share of exact':>15s}")
    for n_lists in (16, 45, 90, 180, 360):
        index = IVFIndex(data.vectors, n_lists)
        for nprobe in range(1, n_lists + 1):
            results = [index.search(q, K, nprobe) for q in data.queries]
            avg = sum(recall(ids, t) for (ids, _), t in zip(results, truth)) / len(truth)
            if avg >= TARGET:
                comparisons = sum(c for _, c in results) / len(results)
                print(f"{n_lists:6d} {nprobe:7d} {avg:7.3f} {comparisons:12,.0f} {comparisons / len(data.vectors):14.1%}")
                break
