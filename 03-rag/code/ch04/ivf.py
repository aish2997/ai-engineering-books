"""An IVF index by hand: k-means, then search only the nearest clusters.

Run from the code/ folder:  python -m ch04.ivf
"""

from __future__ import annotations

import numpy as np

from ch04.data import make_filings


def exact_search(vectors: np.ndarray, query: np.ndarray, k: int) -> np.ndarray:
    """Ids of the k vectors with the highest dot product. Compares with every row."""
    scores = vectors @ query
    return np.argsort(-scores)[:k]


def nearest_centroid(vectors: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """For each vector, the index of the closest centroid (squared Euclidean distance)."""
    distances = (vectors**2).sum(1)[:, None] - 2 * vectors @ centroids.T + (centroids**2).sum(1)[None, :]
    return distances.argmin(axis=1)


def kmeans(vectors: np.ndarray, n_clusters: int, iterations: int = 10, seed: int = 0) -> np.ndarray:
    """Plain k-means. Returns the centroids, shape (n_clusters, dim)."""
    rng = np.random.default_rng(seed)
    centroids = vectors[rng.choice(len(vectors), size=n_clusters, replace=False)].copy()
    for _ in range(iterations):
        assigned = nearest_centroid(vectors, centroids)
        for c in range(n_clusters):
            members = vectors[assigned == c]
            if len(members):  # an empty cluster keeps its old centroid
                centroids[c] = members.mean(axis=0)
    return centroids


class IVFIndex:
    """Inverted file index: one list of vector ids per cluster."""

    def __init__(self, vectors: np.ndarray, n_lists: int, seed: int = 0) -> None:
        self.vectors = vectors
        self.centroids = kmeans(vectors, n_lists, seed=seed)
        assigned = nearest_centroid(vectors, self.centroids)
        self.lists = [np.flatnonzero(assigned == c) for c in range(n_lists)]

    def search(self, query: np.ndarray, k: int = 10, nprobe: int = 1) -> tuple[np.ndarray, int]:
        """Top-k ids from the `nprobe` nearest lists, and how many vectors were compared."""
        to_centroids = ((self.centroids - query) ** 2).sum(axis=1)
        probed = np.argsort(to_centroids)[:nprobe]
        candidates = np.concatenate([self.lists[c] for c in probed])
        scores = self.vectors[candidates] @ query
        top = candidates[np.argsort(-scores)[:k]]
        return top, len(self.centroids) + len(candidates)


def recall(found: np.ndarray, truth: np.ndarray) -> float:
    """ANN recall: the share of the true top k that the index returned."""
    return len(set(found.tolist()) & set(truth.tolist())) / len(truth)


def main() -> None:
    data = make_filings()
    n, k, n_lists = len(data.vectors), 10, 90
    truth = [exact_search(data.vectors, q, k) for q in data.queries]
    index = IVFIndex(data.vectors, n_lists)
    sizes = [len(ids) for ids in index.lists]
    print(f"{n:,} vectors, {data.vectors.shape[1]} dimensions, {len(data.queries)} queries, k={k}")
    print(f"{n_lists} lists; sizes from {min(sizes)} to {max(sizes)}, mean {sum(sizes) / n_lists:.0f}\n")
    print(f"{'nprobe':>8s} {'recall@10':>10s} {'comparisons':>12s} {'share of exact':>15s}")
    for nprobe in (1, 2, 4, 8, 16, 32, 90):
        results = [index.search(q, k, nprobe) for q in data.queries]
        avg_recall = sum(recall(ids, t) for (ids, _), t in zip(results, truth)) / len(truth)
        comparisons = sum(c for _, c in results) / len(results)
        print(f"{nprobe:8d} {avg_recall:10.3f} {comparisons:12,.0f} {comparisons / n:14.1%}")
    print(f"{'exact':>8s} {1.0:10.3f} {n:12,d} {1.0:14.1%}")


if __name__ == "__main__":
    main()
