"""Exercise 4: score the title and the body as separate fields, with a boost.

Run from the code/ folder:  python -m ch02.solutions.ex4_fields
"""

from __future__ import annotations

from typing import Callable

from ragkit import BM25Index, Hit, chunk_corpus, load_corpus, load_questions, terms

from .bm25_tokens import TokenBM25
from .helpers import HEADER, by_kind


def main() -> None:
    chunks = chunk_corpus(load_corpus())
    questions = [q for q in load_questions() if q["doc_id"]]
    title = TokenBM25([terms(f"{c.title} {c.section}") for c in chunks])
    body = TokenBM25([terms(c.text) for c in chunks])

    def fielded(boost: float) -> Callable[[str], list[Hit]]:
        def search(question: str) -> list[Hit]:
            query = terms(question)
            total = [boost * t + b for t, b in zip(title.scores(query), body.scores(query))]
            ranked = sorted(zip(total, range(len(chunks))), key=lambda p: (-p[0], p[1]))
            return [Hit(chunks[i], s) for s, i in ranked[:5] if s > 0]
        return search

    shared = BM25Index(chunks)
    print(f"recall@5 / MRR            {HEADER}")
    print(f"one combined field        {by_kind(lambda q: shared.search(q, k=5), questions)}")
    for boost in [0.0, 0.5, 1.0, 3.0]:
        print(f"title boost {boost:3.1f}           {by_kind(fielded(boost), questions)}")
    # Boost 0 searches the body alone: the chunk no longer knows its company or quarter.

    question = "What was Nordholm's gross margin in the first quarter of 2025?"
    print(f"\n{question}")
    for name, hits in [("combined", shared.search(question, k=3)), ("title boost 1.0", fielded(1.0)(question)[:3])]:
        print(f"  {name:16s}", "  ".join(h.chunk.id.split("#")[0][-2:] + "#" + h.chunk.id.split("#")[1] for h in hits))
    # Summing per-field scores counts "Nordholm" once in the title and again in the body of the
    # Introduction chunk, in full both times. In one combined field the repeat is damped by saturation.


if __name__ == "__main__":
    main()
