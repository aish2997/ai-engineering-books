"""Exercise 1: sweep k1 and b.

Run from the code/ folder:  python -m ch02.solutions.ex1_parameters
"""

from __future__ import annotations

from ragkit import BM25Index, chunk_corpus, load_corpus, load_questions, mrr, recall_at_k


def main() -> None:
    chunks = chunk_corpus(load_corpus())
    questions = [q for q in load_questions() if q["doc_id"]]
    print(f"{'k1':>4s} {'b':>5s} {'recall@5':>9s} {'MRR':>6s}")
    for k1 in [0.0, 0.5, 1.2, 1.5, 3.0]:
        for b in [0.0, 0.75, 1.0]:
            index = BM25Index(chunks, k1=k1, b=b)
            results = [index.search(q["question"], k=5) for q in questions]
            recall = sum(recall_at_k(h, q) for h, q in zip(results, questions)) / len(questions)
            rank = sum(mrr(h, q) for h, q in zip(results, questions)) / len(questions)
            print(f"{k1:4.1f} {b:5.2f} {recall:9.2f} {rank:6.2f}")
    # The defaults are near the best row and no setting rescues the paraphrase questions:
    # parameters reorder chunks that share words with the query, they cannot add a missing word.
    # With 45 questions, a difference of 0.02 is one question. Do not tune on it.


if __name__ == "__main__":
    main()
