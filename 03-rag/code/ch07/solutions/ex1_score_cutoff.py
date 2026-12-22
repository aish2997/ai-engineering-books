"""Exercise 1: drop weak hits before building the prompt.

Run from code/:  python -m ch07.solutions.ex1_score_cutoff

If nothing scores above the cut-off, the prompt has no sources and the
reader abstains. The question is whether one threshold separates the
unanswerable questions from the answerable ones. On this corpus it does not.
"""

from common import get_model
from ragkit import BM25Index, answer, chunk_corpus, load_corpus, load_questions, reader_model

from ..pipeline import is_correct


def main() -> None:
    questions = load_questions()
    index = BM25Index(chunk_corpus(load_corpus()))
    model = get_model(reader_model())
    tops = {q["id"]: index.search(q["question"], k=5) for q in questions}

    print("top BM25 score per unanswerable question:")
    for q in questions:
        if q["answer"] is None:
            print(f"  {tops[q['id']][0].score:5.2f}  {q['question']}")
    answerable_tops = sorted(tops[q["id"]][0].score for q in questions if q["answer"] is not None)
    print(f"top score over the 45 answerable questions: min {answerable_tops[0]:.2f}, "
          f"median {answerable_tops[22]:.2f}, max {answerable_tops[-1]:.2f}\n")

    print(f"{'cut-off':>8s}{'answerable right':>18s}{'unanswerable right':>20s}")
    for cutoff in (0.0, 4.0, 6.0, 8.0, 10.0, 12.0):
        right = {True: 0, False: 0}
        for q in questions:
            hits = [h for h in tops[q["id"]] if h.score >= cutoff]
            right[q["answer"] is None] += is_correct(q, answer(model, q["question"], hits).text)
        print(f"{cutoff:>8.1f}{right[False]:>18d}{right[True]:>20d}")


if __name__ == "__main__":
    main()
