"""Exercise 2: choose the fusion weight on one half of the questions, report it on the other.

Run from code/:  python -m ch08.solutions.ex2_tune_alpha
"""

import random

from ragkit import BM25Index, VectorIndex, chunk_corpus, load_corpus

from ..fusion import HybridIndex
from ..measure import answerable, evaluate

ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def main() -> None:
    chunks = chunk_corpus(load_corpus())
    keyword, vector = BM25Index(chunks), VectorIndex(chunks)
    questions = answerable()

    def mrr_for(alpha: float, subset: list[dict]) -> float:
        index = HybridIndex(keyword, vector, alpha=alpha)
        return evaluate("", lambda q: index.search(q, k=50), subset).mrr

    print(f"{'seed':>4s}{'best alpha on tuning half':>27s}{'MRR there':>11s}{'MRR on held-out half':>22s}{'RRF on held-out half':>22s}")
    for seed in range(5):
        shuffled = questions[:]
        random.Random(seed).shuffle(shuffled)
        tune, held_out = shuffled[:22], shuffled[22:]
        best = max(ALPHAS, key=lambda a: mrr_for(a, tune))
        rrf_index = HybridIndex(keyword, vector)
        rrf_mrr = evaluate("", lambda q: rrf_index.search(q, k=50), held_out).mrr
        print(f"{seed:>4d}{best:>27.1f}{mrr_for(best, tune):>11.2f}{mrr_for(best, held_out):>22.2f}{rrf_mrr:>22.2f}")


if __name__ == "__main__":
    main()
