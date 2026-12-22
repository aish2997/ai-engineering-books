"""Deduplicate cases and report what a dataset covers.

    python -m ch04.coverage ch04/data/helpline_v1.jsonl
"""

from __future__ import annotations

import re
import sys
from collections import Counter

from evalkit import Case, load_cases

TOPICS = ["orders", "refunds", "shipping", "warranty", "out_of_scope"]
FEATURES = ["multi_intent", "vague"]


def normalise(text: str) -> str:
    """Drop placeholders, digits and punctuation; lower-case; collapse spaces."""
    text = re.sub(r"<[A-Z_]+>", " ", text).lower()
    return " ".join(re.sub(r"[^a-z\s]", " ", text).split())


def _shingles(text: str) -> set[tuple[str, ...]]:
    """The set of adjacent word pairs: "where is my order" -> (where, is), (is, my), (my, order)."""
    words = normalise(text).split()
    return set(zip(words, words[1:])) or {tuple(words)}


def similarity(a: str, b: str) -> float:
    """Jaccard similarity: shared word pairs divided by all word pairs in either text."""
    sa, sb = _shingles(a), _shingles(b)
    return len(sa & sb) / len(sa | sb)


def dedupe(cases: list[Case], threshold: float = 0.8) -> tuple[list[Case], list[tuple[str, str]]]:
    """Keep the first of each group of near-identical inputs.

    Returns the kept cases and the (dropped id, kept id) pairs.
    """
    kept: list[Case] = []
    dropped: list[tuple[str, str]] = []
    for case in cases:
        twin = next((k for k in kept if similarity(case.input, k.input) >= threshold), None)
        if twin is None:
            kept.append(case)
        else:
            dropped.append((case.id, twin.id))
    return kept, dropped


def tag_counts(cases: list[Case]) -> Counter:
    return Counter(tag for c in cases for tag in c.tags)


def coverage_report(cases: list[Case], title: str) -> None:
    counts, n = tag_counts(cases), len(cases)
    print(f"{title}: {n} cases")
    sources = Counter(c.metadata.get("source", "?") for c in cases)
    print("  by source: " + ", ".join(f"{s} {k}" for s, k in sources.most_common()))
    for tag in TOPICS + FEATURES:
        k = counts[tag]
        note = "   <-- none" if k == 0 else ("   <-- thin" if k < 5 else "")
        print(f"  {tag:<13} {k:>4}  {k / n:>5.0%}  {'#' * round(40 * k / n)}{note}")


def crosstab(cases: list[Case]) -> None:
    """Topic by feature: a cell with zero cases is a hole in the dataset."""
    print(f"  {'':<13}" + "".join(f"{f:>14}" for f in ["plain"] + FEATURES))
    for topic in TOPICS:
        row = [c for c in cases if topic in c.tags]
        cells = [sum(1 for c in row if not set(FEATURES) & set(c.tags))]
        cells += [sum(1 for c in row if f in c.tags) for f in FEATURES]
        print(f"  {topic:<13}" + "".join(f"{k:>14}" for k in cells))


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "ch04/data/helpline_v1.jsonl"
    cases = load_cases(path)
    unique, dropped = dedupe(cases)
    coverage_report(cases, path)
    crosstab(cases)
    print(f"  near-duplicates: {len(dropped)}")
    for dropped_id, kept_id in dropped[:5]:
        print(f"    {dropped_id} ~ {kept_id}")
