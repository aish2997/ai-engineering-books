"""Exercise 2: add vectors about new topics to an IVF index without retraining it.

Run from the code/ folder:  python -m ch04.solutions.ex2_drift
"""

from __future__ import annotations

import numpy as np

from ch04.ivf import IVFIndex, exact_search, nearest_centroid, recall

DIM, K, NPROBE, LISTS = 128, 10, 8, 64


def unit(x: np.ndarray) -> np.ndarray:
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


class GrowingIVF(IVFIndex):
    def add(self, new: np.ndarray) -> None:
        """Append vectors to the nearest existing list. The centroids do not move."""
        start = len(self.vectors)
        self.vectors = np.vstack([self.vectors, new])
        assigned = nearest_centroid(new, self.centroids)
        for c in np.unique(assigned):
            self.lists[c] = np.concatenate([self.lists[c], start + np.flatnonzero(assigned == c)])


def measure(name: str, index: IVFIndex, queries: np.ndarray) -> None:
    truth = [exact_search(index.vectors, q, K) for q in queries]
    results = [index.search(q, K, NPROBE) for q in queries]
    avg = sum(recall(ids, t) for (ids, _), t in zip(results, truth)) / len(truth)
    comparisons = sum(c for _, c in results) / len(results)
    sizes = [len(ids) for ids in index.lists]
    print(f"{name:42s} {avg:7.3f} {comparisons:12,.0f} {max(sizes):13d}")


if __name__ == "__main__":
    rng = np.random.default_rng(11)
    centres = unit(rng.normal(size=(60, DIM)))

    def sample(count: int, topics: np.ndarray) -> np.ndarray:
        topic = rng.choice(topics, size=count)
        return unit(centres[topic] + 2.0 * rng.normal(size=(count, DIM)) / np.sqrt(DIM))

    old_topics, new_topics = np.arange(0, 30), np.arange(30, 60)
    old, new = sample(4_000, old_topics), sample(4_000, new_topics)
    queries_new = sample(200, new_topics)

    print(f"queries about the new topics, nprobe {NPROBE}, {LISTS} lists")
    print(f"{'index':42s} {'recall':>7s} {'comparisons':>12s} {'largest list':>13s}")
    index = GrowingIVF(old, LISTS)
    index.add(new)
    measure("trained on old topics, new vectors added", index, queries_new)
    measure("retrained on all 8,000 vectors", IVFIndex(np.vstack([old, new]), LISTS), queries_new)
