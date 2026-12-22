"""Exercise 1: give one list more say in reciprocal rank fusion.

Run from code/:  python -m ch08.solutions.ex1_weighted_rrf
"""

from ragkit import BM25Index, VectorIndex, chunk_corpus, load_corpus

from ..fusion import rrf
from ..measure import HEADER, NOTE, evaluate


def main() -> None:
    chunks = chunk_corpus(load_corpus())
    keyword, vector = BM25Index(chunks), VectorIndex(chunks)
    print(HEADER)
    for kw_weight, vec_weight in [(1, 0), (3, 1), (2, 1), (1, 1), (1, 2), (0, 1)]:
        search = lambda q: rrf([keyword.search(q, k=50), vector.search(q, k=50)], weights=[kw_weight, vec_weight])
        print(evaluate(f"RRF weights keyword {kw_weight} : vector {vec_weight}", search).row())
    print(NOTE)


if __name__ == "__main__":
    main()
