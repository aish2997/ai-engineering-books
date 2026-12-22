"""Reranking: an OFFLINE STAND-IN for a cross-encoder.

A real reranker is a model that reads the question and one passage together
and returns a relevance score (chapter 8). This stand-in has the same
interface and the same place in the pipeline. It scores a passage by how many
of the question's concepts appear in the passage body, with half credit for a
concept that appears only in the document title. It is not a model, and its
numbers say nothing about what a real reranker would score.
"""

from __future__ import annotations

from typing import Sequence

from common import CONCEPTS
from ragkit import Hit, terms

_CANON = {word: sorted(group)[0] for group in CONCEPTS for word in group}


def concepts(text: str) -> set[str]:
    """Terms with the toy synonym groups merged and a plural "s" dropped."""
    out = set()
    for term in terms(text):
        term = _CANON.get(term, term)
        out.add(term[:-1] if len(term) > 4 and term.endswith("s") else term)
    return out


def score(question: str, hit: Hit) -> float:
    wanted = concepts(question)
    body = concepts(f"{hit.chunk.section}. {hit.chunk.text}")
    title = concepts(hit.chunk.title)
    return len(wanted & body) + 0.5 * len((wanted & title) - body)


def rerank(question: str, hits: Sequence[Hit], k: int = 5) -> list[Hit]:
    """Re-order the candidates by the stand-in's score; ties keep the first-stage order."""
    scored = [Hit(h.chunk, score(question, h)) for h in hits]
    return sorted(scored, key=lambda h: -h.score)[:k]
