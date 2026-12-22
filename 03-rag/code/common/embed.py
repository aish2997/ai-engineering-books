"""An offline stand-in for an embedding model.

A real embedding model turns text into a list of numbers (a vector) so that
texts with similar meaning get vectors that point in similar directions. Real
models are neural networks you download or call over an API.

`ToyEmbedder` gives the book something with the same interface that runs
anywhere, instantly, with the same output every time. It is deliberately
simple:

* each word is hashed into one of `dim` slots (so the same word always lands
  in the same place);
* words in the same small hand-written concept group ("revenue", "sales",
  "turnover") share a slot, which is the toy's only notion of meaning;
* the vector is scaled to length 1, so the dot product of two vectors is
  their cosine similarity.

It knows nothing about word order, negation or any synonym outside its list.
Chapter 3 shows where that breaks and swaps in a real model.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol, Sequence

Vector = list[float]

_WORD = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")

# Words in one group are treated as the same concept. Deliberately small.
CONCEPTS: list[set[str]] = [
    {"revenue", "revenues", "sales", "turnover", "topline", "sell", "sold"},
    {"profit", "profits", "earnings", "income"},
    {"margin", "margins", "profitability"},
    {"cost", "costs", "expense", "expenses", "spending"},
    {"staff", "employees", "headcount", "workforce", "people"},
    {"forecast", "guidance", "outlook", "expects", "expect", "expected"},
    {"buy", "bought", "acquire", "acquired", "acquisition", "purchase", "purchased"},
    {"boss", "ceo", "chief"},
    {"grew", "growth", "increase", "increased", "rose", "up", "higher"},
    {"fell", "decline", "declined", "decrease", "decreased", "down", "lower", "drop", "dropped"},
    {"factory", "plant", "facility"},
    {"customers", "clients", "subscribers"},
    {"investment", "investments", "capex"},
    {"quarter", "q1", "q2", "q3", "q4"},
]
_CANON: dict[str, str] = {word: sorted(group)[0] for group in CONCEPTS for word in group}


def words(text: str) -> list[str]:
    """Lower-case word and number tokens."""
    return _WORD.findall(text.lower())


class Embedder(Protocol):
    dim: int

    def embed(self, texts: Sequence[str]) -> list[Vector]: ...


class ToyEmbedder:
    """Hashing embedder with a small synonym list. Not a real model."""

    def __init__(self, dim: int = 256, use_concepts: bool = True) -> None:
        self.dim = dim
        self.use_concepts = use_concepts
        self.calls = 0  # number of texts embedded, for cost examples

    def _slot(self, word: str) -> tuple[int, float]:
        digest = hashlib.md5(word.encode()).digest()
        return int.from_bytes(digest[:4], "big") % self.dim, 1.0 if digest[4] % 2 else -1.0

    def embed_one(self, text: str) -> Vector:
        self.calls += 1
        vector = [0.0] * self.dim
        counts: dict[str, int] = {}
        for word in words(text):
            if self.use_concepts:
                word = _CANON.get(word, word)
            counts[word] = counts.get(word, 0) + 1
        for word, count in counts.items():
            slot, sign = self._slot(word)
            vector[slot] += sign * math.sqrt(count)
        norm = math.sqrt(sum(x * x for x in vector)) or 1.0
        return [x / norm for x in vector]

    def embed(self, texts: Sequence[str]) -> list[Vector]:
        return [self.embed_one(t) for t in texts]


def cosine(a: Vector, b: Vector) -> float:
    """Cosine similarity. For unit-length vectors this is the dot product."""
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)
