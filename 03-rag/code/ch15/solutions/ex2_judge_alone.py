"""Exercise 2: measure the judge on its own.

Run from code/:  python -m ch15.solutions.ex2_judge_alone

Give the reader only the correct section for each answerable question
(perfect retrieval), keep the answers that are right, and ask the judge about
each. Every UNSUPPORTED here is a correct answer the judge would have thrown
away: its false-rejection rate, separated from everything upstream.
"""

from __future__ import annotations

from ragkit import Hit, answer, chunk_corpus, is_relevant, load_corpus, load_questions, reader_model

from ..answering import judge_model, supported
from ..evaluate import has_answer


def main() -> None:
    chunks, reader, judge = chunk_corpus(load_corpus()), reader_model(), judge_model()
    right = rejected = 0
    for q in load_questions():
        if not q["doc_id"]:
            continue
        text = answer(reader, q["question"], [Hit(c, 1.0) for c in chunks if is_relevant(c, q)]).text
        if not has_answer(q["answer"], text):
            continue
        right += 1
        quote = text.rsplit(" [", 1)[0]
        if not supported(judge, q["question"], quote)[0]:
            rejected += 1
            print(f"rejected a correct answer: {q['id']}\n  Q: {q['question']}\n  quote: {quote}")
    print(f"\ncorrect answers under perfect retrieval: {right}; rejected by the judge: {rejected} "
          f"({rejected / right:.0%} false rejections)")


if __name__ == "__main__":
    main()
