"""Two retrievers over the sample corpus, both in plain Python.

`KeywordRetriever` is the baseline with deliberate weaknesses: it only sees
whole lowercase words, it treats every word as equally important, and it
searches the chunk text alone, so a table that was split away from its
heading has almost nothing to match on.

`ImprovedRetriever` makes three changes: it indexes each chunk together with
its document title and section heading, it expands the query with synonyms
and abbreviations, and it ranks with BM25 so that rare words count for more.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from ch09.corpus import Chunk

STOPWORDS = set(
    "a an and are as at be by did do does for from has have how in is it its of on or "
    "s that the their this to was were what which who why with during much many".split()
)

# A small hand-written table standing in for what an embedding model gives
# you for free: words that mean the same thing land close together.
EXPANSIONS: dict[str, list[str]] = {
    "revenue": ["rev", "sales"],
    "sales": ["revenue", "rev"],
    "operating": ["op"],
    "adjusted": ["adj"],
    "earnings": ["eps"],
    "people": ["headcount", "employees", "employed"],
    "employees": ["headcount", "employed"],
    "work": ["headcount", "employees"],
    "jobs": ["positions", "workforce"],
    "cutting": ["eliminate", "restructuring"],
    "forecast": ["expect", "outlook"],
    "annual": ["full", "year"],
    "charge": ["priced", "pricing"],
    "seat": ["user", "seats"],
    "ai": ["copilot", "assistant"],
    "helper": ["assistant"],
    "money": ["cash"],
    "third": ["q3"],
    "change": ["up", "down"],
}


def words_only(text: str) -> list[str]:
    """The weak tokeniser: letters only, so 'Q3', 'FY25' and '412' vanish."""
    return [w for w in re.findall(r"[a-z]+", text.lower()) if w not in STOPWORDS and len(w) > 1]


def words_and_numbers(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


class KeywordRetriever:
    """Rank chunks by how many distinct query words they contain."""

    name = "keyword"

    def __init__(self, chunks: list[Chunk], with_headings: bool = False) -> None:
        self.chunks = chunks
        self.with_headings = with_headings
        if with_headings:
            self.name = "keyword+headings"
        self.index = {c.id: set(words_only(self._text(c))) for c in chunks}

    def _text(self, chunk: Chunk) -> str:
        return f"{chunk.doc} {chunk.heading} {chunk.text}" if self.with_headings else chunk.text

    def search(self, query: str, k: int = 5) -> list[str]:
        terms = set(words_only(query))
        scored = [(len(terms & self.index[c.id]), c.id) for c in self.chunks]
        # Highest overlap first; ties fall back to corpus order.
        scored.sort(key=lambda pair: -pair[0])
        return [chunk_id for score, chunk_id in scored if score > 0][:k]


class ImprovedRetriever:
    """Headings in the index, query expansion, and BM25 ranking."""

    name = "improved"

    def __init__(self, chunks: list[Chunk], k1: float = 1.2, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.tokens = {c.id: words_and_numbers(f"{c.doc} {c.heading} {c.text}") for c in chunks}
        self.avg_len = sum(len(t) for t in self.tokens.values()) / len(chunks)
        doc_freq = Counter(w for t in self.tokens.values() for w in set(t))
        n = len(chunks)
        # Inverse document frequency: a word found in few chunks scores high.
        self.idf = {w: math.log(1 + (n - df + 0.5) / (df + 0.5)) for w, df in doc_freq.items()}

    def expand(self, query: str) -> dict[str, float]:
        """Query words at full weight, their expansions at half weight."""
        weights: dict[str, float] = {}
        for word in words_and_numbers(query):
            weights[word] = 1.0
            for extra in EXPANSIONS.get(word, []):
                weights.setdefault(extra, 0.5)
        return weights

    def score(self, weights: dict[str, float], chunk_id: str) -> float:
        tokens = self.tokens[chunk_id]
        counts = Counter(tokens)
        norm = self.k1 * (1 - self.b + self.b * len(tokens) / self.avg_len)
        total = 0.0
        for word, weight in weights.items():
            tf = counts.get(word, 0)
            if tf:
                total += weight * self.idf[word] * tf * (self.k1 + 1) / (tf + norm)
        return total

    def search(self, query: str, k: int = 5) -> list[str]:
        weights = self.expand(query)
        scored = [(self.score(weights, c.id), c.id) for c in self.chunks]
        scored.sort(key=lambda pair: -pair[0])
        return [chunk_id for score, chunk_id in scored if score > 0][:k]
