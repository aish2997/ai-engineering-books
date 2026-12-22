"""Exercise 2: add a reranking stage and measure what it can and cannot fix."""

from ch09.corpus import answer_chunks, load_chunks, load_questions
from ch09.metrics import mean, ndcg_at_k, recall_at_k, reciprocal_rank
from ch09.retrievers import ImprovedRetriever, KeywordRetriever


class Reranked:
    """First stage fetches `fetch` candidates; a second scorer reorders them."""

    def __init__(self, first_stage: KeywordRetriever, scorer: ImprovedRetriever, fetch: int = 10) -> None:
        self.first_stage, self.scorer, self.fetch = first_stage, scorer, fetch
        self.name = f"{first_stage.name}+rerank"

    def search(self, query: str, k: int = 5) -> list[str]:
        candidates = self.first_stage.search(query, self.fetch)
        weights = self.scorer.expand(query)
        return sorted(candidates, key=lambda c: -self.scorer.score(weights, c))[:k]


def main() -> None:
    chunks = load_chunks()
    cases = [c for c in load_questions() if answer_chunks(c)]
    first = KeywordRetriever(chunks, with_headings=True)
    systems = [first, Reranked(first, ImprovedRetriever(chunks))]
    ceiling = mean([recall_at_k(first.search(c.input, 10), answer_chunks(c), 10) for c in cases])
    print(f"first-stage recall@10 (the ceiling for the reranker): {ceiling:.2f}\n")
    print(f"{'system':<26}{'recall@5':>9}{'mrr':>7}{'ndcg@5':>8}")
    for system in systems:
        ranked = [system.search(c.input, 5) for c in cases]
        rec = mean([recall_at_k(r, answer_chunks(c), 5) for r, c in zip(ranked, cases)])
        mrr = mean([reciprocal_rank(r, answer_chunks(c)) for r, c in zip(ranked, cases)])
        ndcg = mean([ndcg_at_k(r, c.expected["relevant"], 5) for r, c in zip(ranked, cases)])
        print(f"{system.name:<26}{rec:>9.2f}{mrr:>7.2f}{ndcg:>8.2f}")
    # The reranker reorders what the first stage found. It lifts MRR and nDCG,
    # and recall@5 only up to first-stage recall@10: a chunk that never made
    # the candidate list cannot be reranked into the answer.


if __name__ == "__main__":
    main()
