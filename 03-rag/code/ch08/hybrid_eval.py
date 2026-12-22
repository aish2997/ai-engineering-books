"""Fuse keyword and vector rankings and measure the result.

Run from code/:  python -m ch08.hybrid_eval
"""

from ragkit import BM25Index, VectorIndex, chunk_corpus, load_corpus

from .fusion import HybridIndex, rrf, weighted
from .measure import HEADER, NOTE, evaluate

QUESTION = "How much did Brenna sell in Q4 2025?"
RIGHT = "BREN-2025-Q4#highlights-1"


def main() -> None:
    chunks = chunk_corpus(load_corpus())
    keyword, vector = BM25Index(chunks), VectorIndex(chunks)

    kw, vec = keyword.search(QUESTION, k=50), vector.search(QUESTION, k=50)
    print(f"raw scores for: {QUESTION}")
    print(f"{'rank':>4s}  {'keyword (BM25)':34s}{'score':>7s}    {'vector (toy)':34s}{'score':>7s}")
    for n in range(3):
        print(f"{n + 1:>4d}  {kw[n].chunk.id:34s}{kw[n].score:>7.3f}    {vec[n].chunk.id:34s}{vec[n].score:>7.3f}")
    kw_rank = next(n for n, h in enumerate(kw, 1) if h.chunk.id == RIGHT)
    vec_rank = next(n for n, h in enumerate(vec, 1) if h.chunk.id == RIGHT)
    print(f"the right chunk, {RIGHT}: keyword rank {kw_rank} (score {kw[kw_rank - 1].score:.3f}), "
          f"vector rank {vec_rank} (score {vec[vec_rank - 1].score:.3f})")

    fused = rrf([kw, vec])
    print("\nreciprocal rank fusion, k=60: top 5")
    for n, hit in enumerate(fused[:5], start=1):
        a = next((i for i, h in enumerate(kw, 1) if h.chunk.id == hit.chunk.id), None)
        b = next((i for i, h in enumerate(vec, 1) if h.chunk.id == hit.chunk.id), None)
        mark = "  <- right" if hit.chunk.id == RIGHT else ""
        print(f"{n:>4d}  {hit.chunk.id:34s}{hit.score:.5f}  = 1/(60+{a}) + 1/(60+{b}){mark}")
    print(f"      the right chunk, keyword rank {kw_rank} and vector rank {vec_rank}, is at fused rank "
          f"{next(n for n, h in enumerate(fused, 1) if h.chunk.id == RIGHT)}")
    mixed = weighted(kw, vec, alpha=0.5)
    print(f"weighted fusion, alpha=0.5: the right chunk is at rank "
          f"{next(n for n, h in enumerate(mixed, 1) if h.chunk.id == RIGHT)}")

    print("\n" + HEADER)
    print(evaluate("keyword (BM25)", lambda q: keyword.search(q, k=50)).row())
    print(evaluate("vector (toy embedder)", lambda q: vector.search(q, k=50)).row())
    for k in (1, 10, 60):
        index = HybridIndex(keyword, vector, rrf_k=k)
        print(evaluate(f"hybrid, RRF k={k}", lambda q: index.search(q, k=50)).row())
    for alpha in (0.2, 0.3, 0.5, 0.7, 0.8):
        index = HybridIndex(keyword, vector, alpha=alpha)
        print(evaluate(f"hybrid, weighted alpha={alpha}", lambda q: index.search(q, k=50)).row())
    print(NOTE)


if __name__ == "__main__":
    main()
