"""Exercise 4: fill the prompt to a token budget instead of a fixed k.

Run from code/:  python -m ch07.solutions.ex4_token_budget
"""

from typing import Sequence

from common import estimate_tokens, get_model
from ragkit import BM25Index, Hit, answer, chunk_corpus, load_corpus, load_questions, reader_model

from ..pipeline import is_correct


def within_budget(hits: Sequence[Hit], budget: int) -> list[Hit]:
    """Take hits in rank order until the next one would exceed the budget."""
    kept: list[Hit] = []
    used = 0
    for hit in hits:
        cost = estimate_tokens(hit.chunk.text) + 30  # 30 for the <source ...> wrapper
        if kept and used + cost > budget:
            break
        kept.append(hit)
        used += cost
    return kept


def main() -> None:
    questions = load_questions()
    index = BM25Index(chunk_corpus(load_corpus()))
    model = get_model(reader_model())
    print(f"{'budget':>7s}{'avg sources':>13s}{'min':>5s}{'max':>5s}{'right':>7s}")
    for budget in (200, 400, 800, 1600):
        counts, right = [], 0
        for q in questions:
            hits = within_budget(index.search(q["question"], k=30), budget)
            counts.append(len(hits))
            right += is_correct(q, answer(model, q["question"], hits).text)
        print(f"{budget:>7d}{sum(counts) / len(counts):>13.1f}{min(counts):>5d}{max(counts):>5d}{right:>7d}")


if __name__ == "__main__":
    main()
