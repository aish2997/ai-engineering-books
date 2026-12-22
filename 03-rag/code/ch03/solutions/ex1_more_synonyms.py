"""Exercise 1: extend the toy's synonym list and measure what it buys.

Run from the code/ folder:  python -m ch03.solutions.ex1_more_synonyms
"""

from __future__ import annotations

from common.embed import ToyEmbedder, Vector, words
from ragkit import VectorIndex, chunk_corpus, load_corpus

from ch03.evaluate import answerable, evaluate, print_table

# Written after reading the event questions that the toy misses.
EXTRA = [
    {"shops", "stores"},
    {"shut", "closed"},
    {"blaze", "fire"},
    {"walkout", "strike"},
    {"halted", "stopped"},
    {"payout", "dividend"},
    {"downtime", "outage"},
]
EXTRA_CANON = {word: sorted(group)[0] for group in EXTRA for word in group}


class ExtendedToy(ToyEmbedder):
    """The shared toy with a few more synonym groups applied first."""

    def embed_one(self, text: str) -> Vector:
        return super().embed_one(" ".join(EXTRA_CANON.get(w, w) for w in words(text)))


if __name__ == "__main__":
    chunks, questions = chunk_corpus(load_corpus()), answerable()
    print_table(
        [
            ("toy, shared synonym list", evaluate(VectorIndex(chunks, ToyEmbedder()), questions)),
            (f"toy, {len(EXTRA)} more groups", evaluate(VectorIndex(chunks, ExtendedToy()), questions)),
        ]
    )
    print(
        "\nEach group fixes at most the question it was written for. The list was written by"
        "\nreading the test questions, so the gain says nothing about the next question a user asks."
    )
