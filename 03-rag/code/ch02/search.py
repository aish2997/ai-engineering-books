"""Keyword search built up in steps: terms, an inverted index, TF-IDF, BM25.

The final `terms`, `BM25Index`, `recall_at_k` and `mrr` live in the shared
ragkit package. This file holds the intermediate versions the chapter walks
through, and two metrics ragkit does not need (precision@k and nDCG).
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Any, Sequence

from ragkit import Chunk, Hit, is_relevant, searchable, terms

# --- step 1: from text to terms ---------------------------------------------

_WORD = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def tokenise(text: str) -> list[str]:
    """Lower-case, then keep runs of letters and digits (and decimals like 24.2)."""
    return _WORD.findall(text.lower())


def stem(word: str) -> str:
    """A deliberately crude stemmer: strip a few English endings. Real ones have many more rules."""
    for suffix in ("ies", "ing", "ed", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return word


# --- step 2: the inverted index ---------------------------------------------


class InvertedIndex:
    """For every term, the chunks that contain it and how often (its postings)."""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self.chunks = list(chunks)
        self.postings: dict[str, dict[int, int]] = defaultdict(dict)
        self.lengths: list[int] = []
        for i, chunk in enumerate(self.chunks):
            counts = Counter(terms(searchable(chunk)))
            self.lengths.append(sum(counts.values()))
            for term, tf in counts.items():
                self.postings[term][i] = tf
        self.avg_length = sum(self.lengths) / max(len(self.lengths), 1)

    def df(self, term: str) -> int:
        """Document frequency: the number of chunks that contain the term."""
        return len(self.postings.get(term, {}))

    def candidates(self, query: str) -> set[int]:
        """Chunks containing at least one query term. Only these can score above zero."""
        return {i for term in set(terms(query)) for i in self.postings.get(term, {})}

    def match_all(self, query: str) -> list[int]:
        """Boolean AND: chunks containing every query term, unranked."""
        sets = [set(self.postings.get(term, {})) for term in set(terms(query))]
        return sorted(set.intersection(*sets)) if sets else []


# --- step 3: TF-IDF -----------------------------------------------------------


def idf_plain(n: int, df: int) -> float:
    """Inverse document frequency: log(N / df). Rare terms score high, common terms near zero."""
    return math.log(n / df) if df else 0.0


def search_tfidf(index: InvertedIndex, query: str, k: int = 5) -> list[Hit]:
    """Score = sum over query terms of tf * idf."""
    n = len(index.chunks)
    scores: dict[int, float] = defaultdict(float)
    for term in terms(query):
        weight = idf_plain(n, index.df(term))
        for i, tf in index.postings.get(term, {}).items():
            scores[i] += tf * weight
    ranked = sorted(scores.items(), key=lambda item: -item[1])[:k]
    return [Hit(index.chunks[i], score) for i, score in ranked if score > 0]


# --- step 4: BM25 over the inverted index --------------------------------------


def idf_bm25(n: int, df: int) -> float:
    """BM25's IDF. The "1 +" inside the log keeps it positive for very common terms."""
    return math.log(1 + (n - df + 0.5) / (df + 0.5))


def tf_part(tf: int, length: int, avg_length: float, k1: float = 1.5, b: float = 0.75) -> float:
    """BM25's term-frequency part: grows with tf, flattens out, and is scaled by chunk length."""
    norm = tf + k1 * (1 - b + b * length / avg_length)
    return tf * (k1 + 1) / norm


def search_bm25(index: InvertedIndex, query: str, k: int = 5, k1: float = 1.5, b: float = 0.75) -> list[Hit]:
    """BM25 that touches only the postings of the query's terms."""
    n = len(index.chunks)
    scores: dict[int, float] = defaultdict(float)
    for term in terms(query):
        weight = idf_bm25(n, index.df(term))
        for i, tf in index.postings.get(term, {}).items():
            scores[i] += weight * tf_part(tf, index.lengths[i], index.avg_length, k1, b)
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]
    return [Hit(index.chunks[i], score) for i, score in ranked]


# --- step 5: metrics ragkit does not include -----------------------------------


def precision_at_k(hits: Sequence[Hit], question: dict[str, Any], k: int = 5) -> float:
    """The share of the top k results that are relevant. Empty slots count against you."""
    return sum(is_relevant(h.chunk, question) for h in hits[:k]) / k


def ndcg_at_k(hits: Sequence[Hit], question: dict[str, Any], k: int = 5) -> float:
    """nDCG with relevance 1 or 0: each relevant hit earns 1 / log2(rank + 1), divided by the best possible.

    With one relevant chunk per question the best possible is 1.0 (the chunk at rank 1).
    """
    gain = sum(1.0 / math.log2(rank + 1) for rank, h in enumerate(hits[:k], start=1) if is_relevant(h.chunk, question))
    n_relevant = max(1, sum(is_relevant(h.chunk, question) for h in hits[:k]))
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, n_relevant + 1))
    return gain / ideal
