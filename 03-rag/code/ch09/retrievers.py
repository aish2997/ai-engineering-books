"""One retriever per technique. Each takes a question dict and returns the top chunks."""

from __future__ import annotations

from typing import Any

from ragkit import Hit

from .search import Kvartal, Question, interleave, rrf
from .steps import Models, decompose, expand, extract_filters, hypothetical, rewrite

POOL = 20  # how deep each list goes before lists are merged
CORPUS_YEARS = {2025}
CORPUS_QUARTERS = {"Q1", "Q2", "Q3", "Q4"}


class Retrievers:
    def __init__(self, kv: Kvartal | None = None, models: Models | None = None) -> None:
        self.kv = kv or Kvartal()
        self.m = models or Models()

    # --- no model ---------------------------------------------------------

    def baseline(self, q: Question) -> list[Hit]:
        return self.kv.search(q["question"])

    def with_history(self, q: Question) -> list[Hit]:
        """The cheap fix for follow-ups: search with the whole conversation glued together."""
        text = " ".join(turn[1] for turn in q.get("history", []) if turn[0] == "user")
        return self.kv.search(f"{text} {q['question']}")

    # --- one technique each -------------------------------------------------

    def rewritten(self, q: Question) -> list[Hit]:
        return self.kv.search(rewrite(self.m.rewriter, q["question"], q.get("history", [])))

    def expanded(self, q: Question, query: str | None = None, where: dict[str, Any] | None = None) -> list[Hit]:
        """Multi-query retrieval: search the question and each rephrasing, merge with RRF."""
        query = query or q["question"]
        queries = [query] + [v for v in expand(self.m.expander, query) if v != query]
        return rrf([self.kv.search(text, POOL, where) for text in queries])

    def hyde(self, q: Question) -> list[Hit]:
        return self.kv.search(hypothetical(self.m.hyde, q["question"]))

    def hyde_plus_question(self, q: Question) -> list[Hit]:
        """Search with both, so the question's own words keep some weight."""
        lists = [self.kv.search(q["question"], POOL), self.kv.search(hypothetical(self.m.hyde, q["question"]), POOL)]
        return rrf(lists)

    def decomposed(self, q: Question) -> list[Hit]:
        subs = decompose(self.m.decomposer, q["question"])
        return interleave([self.kv.search(sub, POOL) for sub in subs])

    def decomposed_expanded(self, q: Question) -> list[Hit]:
        subs = decompose(self.m.decomposer, q["question"])
        return interleave([self.expanded(q, query=sub) for sub in subs])

    # --- filters ------------------------------------------------------------

    def strict_filter(self, q: Question) -> list[Hit]:
        """Apply everything the model extracted as a hard filter."""
        raw = extract_filters(self.m.filters, q["question"])
        where = {key: raw[key] for key in ("ticker", "year", "quarter") if raw.get(key) is not None}
        return self.kv.search(q["question"], where=where)

    def safe_where(self, question: str) -> dict[str, Any]:
        """Keep only filters the question states outright and the corpus can satisfy."""
        raw = extract_filters(self.m.filters, question)
        inferred = set(raw.get("inferred") or [])
        where: dict[str, Any] = {}
        if raw.get("ticker") and "ticker" not in inferred:
            where["ticker"] = raw["ticker"]
        if raw.get("quarter") in CORPUS_QUARTERS and "quarter" not in inferred:
            where["quarter"] = raw["quarter"]
        if raw.get("year") in CORPUS_YEARS and "year" not in inferred:
            where["year"] = raw["year"]
        return where

    def safe_filter(self, q: Question) -> list[Hit]:
        where = self.safe_where(q["question"])
        return self.kv.search(q["question"], where=where) or self.kv.search(q["question"])

    # --- everything together --------------------------------------------------

    def combined(self, q: Question) -> list[Hit]:
        """Rewrite, split if needed, then for each part: safe filters and multi-query search."""
        standalone = rewrite(self.m.rewriter, q["question"], q.get("history", []))
        subs = decompose(self.m.decomposer, standalone) if _looks_multi_part(standalone) else [standalone]
        lists = []
        for sub in subs:
            where = self.safe_where(sub)
            lists.append(self.expanded(q, query=sub, where=where) or self.expanded(q, query=sub))
        return interleave(lists)


def _looks_multi_part(question: str) -> bool:
    """A cheap gate so that single-fact questions never reach the decomposer."""
    low = f" {question.lower()} "
    names = sum(name in low for name in ("nordholm", "vintra", "solvik", "brenna", "kaldera"))
    return names > 1 or any(cue in low for cue in (" compare ", " between ", " each ", " than ", "how many", " or "))
