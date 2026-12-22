"""Exercise 4: a memory estimate for a vector index.

Run from the code/ folder:  python -m ch04.solutions.ex4_memory
The graph overhead uses hnswlib's documented rule of thumb, "roughly M * 8-10 bytes per
stored element" (ALGO_PARAMS.md, checked 13 December 2026); other engines differ.
"""

from __future__ import annotations

BYTES_PER_DIM = {"float32": 4.0, "float16": 2.0, "int8": 1.0, "binary": 1 / 8}


def index_gb(n: int, dim: int, storage: str = "float32", hnsw_m: int = 0) -> float:
    vector_bytes = dim * BYTES_PER_DIM[storage]
    graph_bytes = hnsw_m * 10  # upper end of the rule of thumb; 0 means no graph
    return n * (vector_bytes + graph_bytes) / 1e9


if __name__ == "__main__":
    print(f"{'vectors':>12s} {'dim':>5s} {'storage':>8s} {'HNSW M':>7s} {'GB':>8s}")
    for n, dim, storage, m in [
        (1_000_000, 384, "float32", 0),
        (1_000_000, 384, "float32", 16),
        (1_000_000, 1536, "float32", 16),
        (1_000_000, 1536, "int8", 16),
        (1_000_000, 1536, "binary", 16),
        (100_000_000, 1536, "float32", 16),
        (100_000_000, 1536, "int8", 16),
        (100_000_000, 1536, "binary", 16),
    ]:
        print(f"{n:12,d} {dim:5d} {storage:>8s} {m or '-':>7} {index_gb(n, dim, storage, m):8.1f}")
