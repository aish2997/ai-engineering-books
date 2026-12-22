"""Exercise 1: do character n-grams cope better with typos?

python -m ch12.solutions.ex1_char_ngrams
"""

from __future__ import annotations

import random

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from ..data import labels, load_tickets, split, texts
from ..generate_tickets import _typo


def add_typos(text: str, rng: random.Random) -> str:
    """A typo in every word of five letters or more."""
    return " ".join(_typo(word, rng) for word in text.split())


def accuracy(pipeline, tickets: list[dict], inputs: list[str]) -> float:
    return sum(p == y for p, y in zip(pipeline.predict(inputs), labels(tickets))) / len(tickets)


def main() -> None:
    train, _, test = split(load_tickets())
    rng = random.Random(1)
    noisy = [add_typos(t, rng) for t in texts(test)]
    print(f"clean: {texts(test)[3]!r}")
    print(f"noisy: {noisy[3]!r}")
    features = {
        "word 1-2 grams": TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        "char 2-5 grams": TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
    }
    print(f"{'features':<16} {'clean test':>11} {'typo-heavy test':>16}")
    for name, vectorizer in features.items():
        pipeline = make_pipeline(vectorizer, LogisticRegression(C=10, max_iter=1000))
        pipeline.fit(texts(train), labels(train))
        print(f"{name:<16} {accuracy(pipeline, test, texts(test)):>11.1%} {accuracy(pipeline, test, noisy):>16.1%}")


if __name__ == "__main__":
    main()
