"""Exercise 1: how many sections to retrieve.

Run from the code/ folder:  python -m ch01.solutions.ex1_top_k
"""

from __future__ import annotations

from common import get_model
from ragkit import BM25Index, answer, chunk_corpus, load_corpus, load_questions, reader_model, recall_at_k

from ..stages import dollars, is_correct, prompt_tokens, retrieve


def main() -> None:
    index = BM25Index(chunk_corpus(load_corpus()))
    model = get_model(reader_model())
    questions = load_questions()
    answerable = [q for q in questions if q["doc_id"]]
    print(f"{'k':>3s} {'section found':>14s} {'right answers':>14s} {'mean tokens':>12s} {'$/1,000 q':>10s}")
    for k in [1, 3, 5, 10, 20]:
        found = right = tokens = 0
        for q in questions:
            hits = retrieve(index, q["question"], k=k)
            result = answer(model, q["question"], hits)
            right += is_correct(result, q)
            tokens += prompt_tokens(q["question"], result.chunks)
            if q["doc_id"]:
                found += int(recall_at_k(hits, q, k=k))
        mean = tokens / len(questions)
        print(f"{k:3d} {found:11d}/{len(answerable)} {right:11d}/{len(questions)} {mean:12,.0f} {dollars(mean) * 1000:10.2f}")
    # More sections find the right one more often, and cost more. With this crude reader the
    # extra sections also add wrong sentences to choose from, so answers do not improve in step.


if __name__ == "__main__":
    main()
