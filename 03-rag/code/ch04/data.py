"""A seeded synthetic stand-in for Kvartal's grown corpus.

8,000 chunk vectors of 128 dimensions. Each chunk is about one of 60 topics
(its vector is the topic's direction plus enough noise that topics overlap) and carries a company and a
year that are independent of the topic, as they are in real filings: every
company writes about margins every year.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N, DIM, TOPICS, NOISE = 8_000, 128, 60, 2.0
COMPANIES, YEARS = 100, (2022, 2023, 2024, 2025)


@dataclass
class Filings:
    vectors: np.ndarray  # (N, DIM) float32, each row of length 1
    company: np.ndarray  # (N,) int, 0..COMPANIES-1
    year: np.ndarray  # (N,) int
    queries: np.ndarray  # (n_queries, DIM) float32, each row of length 1


def _unit(x: np.ndarray) -> np.ndarray:
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def make_filings(n: int = N, n_queries: int = 200, seed: int = 4) -> Filings:
    rng = np.random.default_rng(seed)
    centres = _unit(rng.normal(size=(TOPICS, DIM)))

    def sample(count: int) -> np.ndarray:
        topic = rng.integers(0, TOPICS, size=count)
        return _unit(centres[topic] + NOISE * rng.normal(size=(count, DIM)) / np.sqrt(DIM))

    vectors = sample(n)
    company = rng.integers(0, COMPANIES, size=n)
    year = rng.choice(YEARS, size=n)
    return Filings(vectors, company, year, sample(n_queries))
