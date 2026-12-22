"""Shared helpers for chapter 6: indexes over any text, evidence-based relevance, one evaluation loop.

The shared `ragkit` judges a chunk relevant if it comes from the right
report and section. That works when one chunk is one section. This chapter
cuts documents in many other ways, so it uses a stricter test that works
for any chunking: a chunk is relevant only if it is from the right report
and contains the sentence that states the answer (the evidence). At the
shared defaults the two tests agree.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from common import get_model
from common.embed import Embedder, ToyEmbedder
from common.llm import estimate_tokens
from ragkit import BM25Index, Chunk, Hit, VectorIndex, answer, build_prompt, load_questions, reader_model, searchable, terms
from ragkit.core import CORPUS

TextOf = Callable[[Chunk], str]


def text_only(chunk: Chunk) -> str:
    """Index the chunk's own words and nothing else."""
    return chunk.text


class KeywordIndex(BM25Index):
    """`BM25Index`, with a choice of which text is indexed for each chunk."""

    def __init__(self, chunks: Sequence[Chunk], text_of: TextOf = searchable, k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = list(chunks)
        self.k1, self.b = k1, b
        self.term_counts = [Counter(terms(text_of(c))) for c in self.chunks]
        self.lengths = [sum(tc.values()) for tc in self.term_counts]
        self.avg_length = sum(self.lengths) / max(len(self.lengths), 1)
        self.doc_freq: Counter[str] = Counter()
        for tc in self.term_counts:
            self.doc_freq.update(tc.keys())


class EmbeddingIndex(VectorIndex):
    """`VectorIndex`, with a choice of which text is embedded for each chunk."""

    def __init__(self, chunks: Sequence[Chunk], text_of: TextOf = searchable, embedder: Embedder | None = None) -> None:
        self.chunks = list(chunks)
        self.embedder = embedder or ToyEmbedder()
        self.vectors = self.embedder.embed([text_of(c) for c in self.chunks])


# --- evidence: the sentence that states each answer --------------------------


def _facts() -> dict[str, dict[str, Any]]:
    return {f["doc_id"]: f for f in json.loads((CORPUS / "facts.json").read_text())}


def evidence(question: dict[str, Any], facts: dict[str, dict[str, Any]]) -> str:
    """The exact words in the report that state the answer to this question."""
    f = facts[question["doc_id"]]
    kind = question["id"].rsplit("-", 1)[-1]
    if kind == "event":
        return f["event"]
    if kind == "gm":
        return f"The gross margin was {f['gross_margin']} percent."
    if kind == "sales":
        return f"amounted to {f['currency']} {f['sales']:,} million."
    return f"The group had {f['employees']:,} employees at the end of the quarter."


def answerable_questions() -> list[dict[str, Any]]:
    """The 45 answerable questions, each with its evidence sentence attached."""
    facts = _facts()
    out = []
    for q in load_questions():
        if q["doc_id"]:
            out.append({**q, "evidence": evidence(q, facts)})
    return out


def _flat(text: str) -> str:
    return " ".join(text.split())


def has_evidence(chunk: Chunk, question: dict[str, Any]) -> bool:
    return chunk.doc_id == question["doc_id"] and _flat(question["evidence"]) in _flat(chunk.text)


def is_correct(text: str, question: dict[str, Any]) -> bool:
    """The answer is right if every part of the expected answer appears in it.

    "Tessmar Pumpen, for SEK 640 million" has two parts. A part must not be
    the inside of a longer number: "12" does not match "2,112".
    """
    parts = [part.removeprefix("for ").strip() for part in question["answer"].split(", ")]
    return all(re.search(rf"(?<![\d,.]){re.escape(part)}(?![,.]?\d)", text) for part in parts)


# --- one evaluation loop for every strategy ----------------------------------

Search = Callable[[str], list[Hit]]


@dataclass
class Result:
    name: str
    chunks: int
    recall: float
    mrr: float
    accuracy: float
    prompt_tokens: float  # average size of the prompt sent to the reader

    def row(self) -> str:
        return (f"{self.name:42s} {self.chunks:6d} {self.recall:9.2f} {self.mrr:6.2f} "
                f"{self.accuracy:9.2f} {self.prompt_tokens:8.0f}")


HEADER = f"{'strategy':42s} {'chunks':>6s} {'recall@5':>9s} {'MRR':>6s} {'accuracy':>9s} {'prompt':>8s}"


def evaluate(name: str, n_chunks: int, search: Search, questions: Sequence[dict[str, Any]], k: int = 5) -> Result:
    model = get_model(reader_model())
    recall = rank = right = tokens = 0.0
    for q in questions:
        hits = search(q["question"])[:k]
        found = [i for i, h in enumerate(hits, start=1) if has_evidence(h.chunk, q)]
        recall += 1.0 if found else 0.0
        rank += 1.0 / found[0] if found else 0.0
        result = answer(model, q["question"], hits)
        right += is_correct(result.text, q)
        tokens += estimate_tokens(build_prompt(q["question"], [h.chunk for h in hits]))
    n = len(questions)
    return Result(name, n_chunks, recall / n, rank / n, right / n, tokens / n)
