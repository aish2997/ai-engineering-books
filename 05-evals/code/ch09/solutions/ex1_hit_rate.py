"""Exercise 1: hit rate@k, and where it disagrees with recall@k."""

from ch09.corpus import answer_chunks, load_chunks, load_questions
from ch09.metrics import mean, recall_at_k
from ch09.retrievers import ImprovedRetriever, KeywordRetriever


def hit_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """1 if at least one relevant chunk is in the top k, else 0."""
    return float(bool(set(ranked[:k]) & relevant))


def main() -> None:
    chunks = load_chunks()
    cases = [c for c in load_questions() if answer_chunks(c)]
    print(f"{'retriever':<12}{'slice':<12}{'hit@5':>8}{'recall@5':>10}")
    for retriever in (KeywordRetriever(chunks), ImprovedRetriever(chunks)):
        for tag in ("all", "multi_hop"):
            subset = [c for c in cases if tag == "all" or tag in c.tags]
            ranked = [retriever.search(c.input, 5) for c in subset]
            hit = mean([hit_at_k(r, answer_chunks(c), 5) for r, c in zip(ranked, subset)])
            rec = mean([recall_at_k(r, answer_chunks(c), 5) for r, c in zip(ranked, subset)])
            print(f"{retriever.name:<12}{tag:<12}{hit:>8.2f}{rec:>10.2f}")
    # On multi-hop questions a hit is not enough: the answer needs both chunks.
    # Hit rate reports 1.0 for a question that recall correctly scores 0.5.


if __name__ == "__main__":
    main()
