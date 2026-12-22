"""Exercise 3: how far must post-filtering over-fetch before it returns a full top 5?

Run from the code/ folder:  python -m ch04.solutions.ex3_overfetch
"""

from __future__ import annotations

import numpy as np

from ch04.data import make_filings
from ch04.filtering import K
from ch04.ivf import exact_search

if __name__ == "__main__":
    data = make_filings()
    rng = np.random.default_rng(7)
    companies = rng.integers(0, 100, size=len(data.queries))
    years = rng.choice((2022, 2023, 2024, 2025), size=len(data.queries))
    filters = {
        "year": [data.year == y for y in years],
        "company": [data.company == c for c in companies],
        "company and year": [(data.company == c) & (data.year == y) for c, y in zip(companies, years)],
    }
    # Exact search here, so the only thing measured is the effect of filtering afterwards.
    ranked = [exact_search(data.vectors, q, len(data.vectors)) for q in data.queries]
    print(f"smallest fetch size for which 95% of queries get {K} results after the filter")
    print(f"{'filter':18s} {'rows passing':>13s} {'fetch needed':>13s} {'k / share passing':>18s}")
    for name, masks in filters.items():
        share = sum(m.mean() for m in masks) / len(masks)
        # For each query: the position in the ranking of the K-th row that passes.
        needed = sorted(int(np.flatnonzero(m[r])[K - 1]) + 1 for m, r in zip(masks, ranked))
        fetch = needed[int(0.95 * len(needed)) - 1]
        print(f"{name:18s} {share:12.2%} {fetch:13,d} {K / share:18,.0f}")
