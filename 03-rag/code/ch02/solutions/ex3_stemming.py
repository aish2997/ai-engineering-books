"""Exercise 3: index stems instead of words.

Run from the code/ folder:  python -m ch02.solutions.ex3_stemming
"""

from __future__ import annotations

from typing import Callable

from ragkit import Hit, chunk_corpus, load_corpus, load_questions, searchable, terms

from ..search import stem
from .bm25_tokens import TokenBM25
from .helpers import HEADER, by_kind


def main() -> None:
    chunks = chunk_corpus(load_corpus())
    questions = [q for q in load_questions() if q["doc_id"]]

    def searcher(analyse: Callable[[str], list[str]]) -> Callable[[str], list[Hit]]:
        index = TokenBM25([analyse(searchable(c)) for c in chunks])

        def search(question: str) -> list[Hit]:
            scored = sorted(zip(index.scores(analyse(question)), range(len(chunks))), key=lambda p: (-p[0], p[1]))
            return [Hit(chunks[i], s) for s, i in scored[:5] if s > 0]

        return search

    def stems(text: str) -> list[str]:
        return [stem(t) for t in terms(text)]

    print(f"recall@5 / MRR      {HEADER}")
    print(f"words               {by_kind(searcher(terms), questions)}")
    print(f"stems               {by_kind(searcher(stems), questions)}")
    print()
    for a, b in [("shops", "stores"), ("employees", "employee"), ("acquisition", "acquire"), ("sell", "sales")]:
        print(f"stem({a!r}) = {stem(a)!r:14s} stem({b!r}) = {stem(b)!r:12s} {'match' if stem(a) == stem(b) else 'no match'}")
    # Stemming merges forms of one word. It does nothing for two different words with one meaning.


if __name__ == "__main__":
    main()
