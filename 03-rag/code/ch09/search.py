"""Search helpers for chapter 9: the baseline, merging result lists, and scoring.

Everything here is plain code with no model in it. The model steps that turn
a user's message into better queries are in `steps.py`.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Sequence

from ragkit import BM25Index, Chunk, Hit, chunk_corpus, load_corpus, load_questions

DATA = Path(__file__).parent / "data"
Question = dict[str, Any]
Retriever = Callable[[Question], list[Hit]]


def load_jsonl(name: str) -> list[Question]:
    return [json.loads(line) for line in (DATA / name).read_text().splitlines() if line.strip()]


def shared_questions() -> list[Question]:
    """The 45 answerable questions from the shared set."""
    return [q for q in load_questions() if q["doc_id"]]


class Kvartal:
    """The baseline: keyword search over the shared corpus, with an optional metadata filter."""

    def __init__(self) -> None:
        self.chunks: list[Chunk] = chunk_corpus(load_corpus())
        self.index = BM25Index(self.chunks)

    def search(self, query: str, k: int = 5, where: dict[str, Any] | None = None) -> list[Hit]:
        if not where:
            return self.index.search(query, k)
        # Score everything, then keep the chunks whose metadata matches. With
        # exact search this gives the same result as filtering first.
        hits = self.index.search(query, k=len(self.chunks))
        return [h for h in hits if all(h.chunk.meta.get(f) == v for f, v in where.items())][:k]


def rrf(result_lists: Sequence[Sequence[Hit]], k: int = 5, c: int = 60) -> list[Hit]:
    """Reciprocal rank fusion: a chunk scores 1/(c + rank) in each list it appears in."""
    scores: dict[str, float] = defaultdict(float)
    chunks: dict[str, Chunk] = {}
    for hits in result_lists:
        for rank, hit in enumerate(hits, start=1):
            scores[hit.chunk.id] += 1.0 / (c + rank)
            chunks[hit.chunk.id] = hit.chunk
    ranked = sorted(scores, key=lambda cid: -scores[cid])[:k]
    return [Hit(chunks[cid], scores[cid]) for cid in ranked]


def interleave(result_lists: Sequence[Sequence[Hit]], k: int = 5) -> list[Hit]:
    """Round-robin merge: first of each list, then second of each, without repeats.

    Used for sub-questions, where every list must be represented; RRF would
    favour whichever sub-question has chunks that several lists agree on.
    """
    out: list[Hit] = []
    seen: set[str] = set()
    for rank in range(max((len(hits) for hits in result_lists), default=0)):
        for hits in result_lists:
            if rank < len(hits) and hits[rank].chunk.id not in seen:
                seen.add(hits[rank].chunk.id)
                out.append(hits[rank])
    return out[:k]


# --- scoring ----------------------------------------------------------------


def wanted(question: Question) -> list[tuple[str, str]]:
    """The (report, section) pairs a question needs: one for most, several for comparisons."""
    if "sources" in question:
        return [tuple(s) for s in question["sources"]]
    return [(question["doc_id"], question["section"])]


def found(hits: Sequence[Hit], source: tuple[str, str], k: int = 5) -> int:
    """Rank (1-based) of the first chunk from this report section in the top k, or 0."""
    for rank, hit in enumerate(hits[:k], start=1):
        if (hit.chunk.doc_id, hit.chunk.section) == source:
            return rank
    return 0


def score(hits: Sequence[Hit], question: Question, k: int = 5) -> tuple[float, float]:
    """(recall@k, reciprocal rank), each averaged over the sources the question needs."""
    ranks = [found(hits, source, k=len(hits)) for source in wanted(question)]
    recall = sum(1 for r in ranks if 0 < r <= k) / len(ranks)
    rr = sum(1.0 / r for r in ranks if r) / len(ranks)
    return recall, rr


def evaluate(retrieve: Retriever, questions: Sequence[Question], k: int = 5) -> dict[str, tuple[float, float, int]]:
    """Mean recall@k and MRR per question kind, plus the count."""
    by_kind: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for q in questions:
        by_kind[q["kind"]].append(score(retrieve(q), q, k))
    return {kind: (sum(s[0] for s in v) / len(v), sum(s[1] for s in v) / len(v), len(v)) for kind, v in by_kind.items()}


def table(rows: Sequence[tuple[str, Retriever]], questions: Sequence[Question], kinds: Sequence[str]) -> str:
    """One line per technique, one recall@5 / MRR pair per question kind."""
    counts = {kind: sum(1 for q in questions if q["kind"] == kind) for kind in kinds}
    header = f"{'':28s}" + "".join(f"{kind + ' (' + str(counts[kind]) + ')':>18s}" for kind in kinds)
    lines = [header, f"{'':28s}" + "".join(f"{'recall@5   MRR':>18s}" for _ in kinds)]
    for name, retrieve in rows:
        result = evaluate(retrieve, questions)
        lines.append(f"{name:28s}" + "".join(f"{result[kind][0]:>12.2f}{result[kind][1]:>6.2f}" for kind in kinds))
    return "\n".join(lines)
