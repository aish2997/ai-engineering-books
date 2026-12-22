"""Exercise 2: a hand-written synonym list, applied to the query.

Run from the code/ folder:  python -m ch02.solutions.ex2_synonyms
"""

from __future__ import annotations

from ragkit import BM25Index, Hit, chunk_corpus, load_corpus, load_questions, terms

from .helpers import HEADER, by_kind

# Each key expands to extra query terms. Written after reading the failing questions.
SYNONYMS = {
    "sell": ["sales", "revenue", "turnover"],
    "workforce": ["employees"],
    "q1": ["first"], "q2": ["second"], "q3": ["third"], "q4": ["fourth"],
    "buy": ["acquisition"],
    "boss": ["chief", "executive"],
}


def expand(query: str) -> str:
    extra = [s for t in terms(query) for s in SYNONYMS.get(t, [])]
    return query + " " + " ".join(extra)


def main() -> None:
    index = BM25Index(chunk_corpus(load_corpus()))
    questions = [q for q in load_questions() if q["doc_id"]]

    def plain(question: str) -> list[Hit]:
        return index.search(question, k=5)

    def expanded(question: str) -> list[Hit]:
        return index.search(expand(question), k=5)

    print(expand("How much did Brenna sell in Q2 2025?"))
    print(f"\nrecall@5 / MRR      {HEADER}")
    print(f"BM25                {by_kind(plain, questions)}")
    print(f"BM25 + synonyms     {by_kind(expanded, questions)}")
    # The list fixes the questions it was written for. It was written by looking at the test
    # questions, so this number says nothing about new questions: that needs a held-out set.
    # Every new company word ("net sales", "operating revenue", "top line") is another entry.


if __name__ == "__main__":
    main()
