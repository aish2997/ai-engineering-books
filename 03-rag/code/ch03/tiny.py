"""An embedder small enough to read in one sitting, built in three steps.

Run from the code/ folder:  python -m ch03.tiny
"""

from __future__ import annotations

import hashlib
import math

from common.embed import words

DIM = 256

# Step 3's only notion of meaning: words in one group count as the same word.
SYNONYMS = [
    {"revenue", "sales", "turnover", "sell", "sold"},
    {"staff", "employees", "workforce"},
]
CANON = {word: sorted(group)[0] for group in SYNONYMS for word in group}


def slot(word: str) -> int:
    """The same word always lands in the same one of DIM slots."""
    return int.from_bytes(hashlib.md5(word.encode()).digest()[:4], "big") % DIM


def embed_counts(text: str) -> list[float]:
    """Step 1: count the words that fall into each slot."""
    vector = [0.0] * DIM
    for word in words(text):
        vector[slot(word)] += 1.0
    return vector


def normalise(vector: list[float]) -> list[float]:
    """Step 2: scale the vector to length 1."""
    length = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / length for x in vector]


def embed_synonyms(text: str) -> list[float]:
    """Step 3: map each word to its group's canonical word before hashing."""
    vector = [0.0] * DIM
    for word in words(text):
        vector[slot(CANON.get(word, word))] += 1.0
    return normalise(vector)


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def cosine(a: list[float], b: list[float]) -> float:
    return dot(a, b) / (math.sqrt(dot(a, a)) * math.sqrt(dot(b, b)) or 1.0)


QUERY = "How much did Brenna sell"
PASSAGES = [
    "Brenna turnover amounted to DKK 9,183 million",
    "Brenna had 15,272 employees",
    "The board proposed a dividend",
]


def main() -> None:
    v = embed_counts(QUERY)
    print(f"query: {QUERY!r}")
    print("step 1, non-zero slots: ", {i: int(x) for i, x in enumerate(v) if x})
    print(f"  length {math.sqrt(dot(v, v)):.3f}")
    n = normalise(v)
    print("step 2, normalised:     ", {i: round(x, 2) for i, x in enumerate(n) if x})
    print(f"  length {math.sqrt(dot(n, n)):.3f}")

    print("\nSimilarity of the query to three passages:")
    print(f"  {'passage':48s} {'no synonyms':>11s} {'synonyms':>9s}")
    for passage in PASSAGES:
        plain = cosine(embed_counts(QUERY), embed_counts(passage))
        syn = dot(embed_synonyms(QUERY), embed_synonyms(passage))
        print(f"  {passage:48s} {plain:11.2f} {syn:9.2f}")

    print("\nDot product and cosine on vectors that are not normalised:")
    short = embed_counts("Brenna turnover")
    long = embed_counts("Brenna turnover " * 5)
    q = embed_counts("Brenna turnover")
    print(f"  short passage: dot {dot(q, short):5.1f}   cosine {cosine(q, short):.2f}")
    print(f"  same text x5:  dot {dot(q, long):5.1f}   cosine {cosine(q, long):.2f}")


if __name__ == "__main__":
    main()
