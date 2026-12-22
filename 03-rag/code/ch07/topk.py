"""How many chunks to pass, and in what order.

Run from code/:  python -m ch07.topk
"""

from typing import Sequence

from common import get_model
from ragkit import Hit, answer, load_questions, reader_model

from .pipeline import build, is_correct


def best_last(hits: Sequence[Hit]) -> list[Hit]:
    """Reverse the ranking so the best source sits next to the question."""
    return list(reversed(hits))


def main() -> None:
    questions = load_questions()
    answerable = [q for q in questions if q["doc_id"]]
    model = get_model(reader_model())
    index = build("keyword").index
    rankings = {q["id"]: index.search(q["question"], k=20) for q in questions}

    print("keyword search, 48 questions (45 answerable)")
    print(f"{'k':>3s}{'recall@k':>10s}{'right, best first':>19s}{'right, best last':>18s}{'prompt tokens':>15s}")
    for k in (1, 2, 3, 5, 8, 10, 20):
        found = sum(1 for q in answerable if any(
            h.chunk.doc_id == q["doc_id"] and h.chunk.section == q["section"] for h in rankings[q["id"]][:k]))
        first = last = tokens = 0
        for q in questions:
            hits = rankings[q["id"]][:k]
            a = answer(model, q["question"], hits)
            first += is_correct(q, a.text)
            last += is_correct(q, answer(model, q["question"], best_last(hits)).text)
            tokens += a.reply.input_tokens
        print(f"{k:>3d}{found / len(answerable):>10.2f}{first:>19d}{last:>18d}{tokens // len(questions):>15d}")


if __name__ == "__main__":
    main()
