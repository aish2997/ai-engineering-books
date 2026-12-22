"""Exercise 3: after reranking, how few sources can the prompt carry?

Run from code/:  python -m ch08.solutions.ex3_fewer_sources
"""

from common import estimate_tokens
from ragkit import BM25Index, VectorIndex, build_prompt, chunk_corpus, load_corpus

from ..fusion import HybridIndex
from ..measure import answerable, evaluate
from ..rerank import OverlapScorer, rerank


def main() -> None:
    chunks = chunk_corpus(load_corpus())
    hybrid = HybridIndex(BM25Index(chunks), VectorIndex(chunks))
    scorer = OverlapScorer(period_rule=True)
    questions = answerable()
    stages = {
        "hybrid RRF": lambda q: hybrid.search(q, k=50),
        "hybrid -> stand-in reranker": lambda q: rerank(q, hybrid.search(q, k=50), scorer),
    }
    print(f"{'':30s}{'k':>3s}{'recall@k':>10s}{'prompt tokens':>15s}")
    for name, search in stages.items():
        scores = evaluate(name, search)
        for k in (1, 3, 5):
            tokens = sum(estimate_tokens(build_prompt(q["question"], [h.chunk for h in search(q["question"])[:k]]))
                         for q in questions) // len(questions)
            print(f"{name:30s}{k:>3d}{scores.recall[k]:>10.2f}{tokens:>15d}")


if __name__ == "__main__":
    main()
