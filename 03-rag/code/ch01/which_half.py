"""For every wrong answer of the retrieval pipeline, say which half failed.

Run from the code/ folder:  python -m ch01.which_half
"""

from __future__ import annotations

from collections import Counter

from common import get_model
from ragkit import BM25Index, answer, chunk_corpus, load_corpus, load_questions, reader_model, recall_at_k

from .stages import is_correct, retrieve


def diagnose(question: dict, hits: list, correct: bool) -> str:
    if correct:
        return "correct"
    if question["answer"] is None:
        return "answered a question the corpus cannot answer"
    if recall_at_k(hits, question, k=len(hits)) == 0.0:
        return "retrieval: the right section was not in the prompt"
    return "generation: the right section was in the prompt"


def main() -> None:
    index = BM25Index(chunk_corpus(load_corpus()))
    model = get_model(reader_model())
    outcomes: Counter[str] = Counter()
    examples: dict[str, tuple[str, str]] = {}
    for q in load_questions():
        hits = retrieve(index, q["question"], k=5)
        result = answer(model, q["question"], hits)
        outcome = diagnose(q, hits, is_correct(result, q))
        outcomes[outcome] += 1
        examples.setdefault(outcome, (q["question"], result.text))
    for outcome, count in outcomes.most_common():
        print(f"{count:3d}  {outcome}")
    print()
    for outcome, (question, text) in examples.items():
        if outcome != "correct":
            print(f"{outcome}\n  Q: {question}\n  A: {text}\n")


if __name__ == "__main__":
    main()
