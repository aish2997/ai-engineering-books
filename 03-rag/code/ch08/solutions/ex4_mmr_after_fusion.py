"""Exercise 4: MMR as the last step after hybrid fusion.

Run from code/:  python -m ch08.solutions.ex4_mmr_after_fusion

The fused scores are RRF scores, not cosines, so MMR's relevance term is
recomputed as the cosine between the query and each candidate.
"""

from ragkit import BM25Index, VectorIndex, chunk_corpus, load_corpus

from ..fusion import HybridIndex
from ..measure import HEADER, NOTE, evaluate
from ..mmr import mmr


def main() -> None:
    chunks = chunk_corpus(load_corpus())
    vector = VectorIndex(chunks)
    hybrid = HybridIndex(BM25Index(chunks), vector)
    vectors = {c.id: v for c, v in zip(vector.chunks, vector.vectors)}
    print(HEADER)
    print(evaluate("hybrid RRF, top 5", lambda q: hybrid.search(q, k=5)).row())
    for lam in (0.9, 0.8, 0.7):
        search = lambda q: mmr(vector.embedder.embed([q])[0], hybrid.search(q, k=20), vectors, k=5, lam=lam)
        print(evaluate(f"hybrid top 20 -> MMR, lambda {lam}", search).row())
    print(NOTE)
    print("(each row returns only 5 results, so R@20 equals R@5)")


if __name__ == "__main__":
    main()
