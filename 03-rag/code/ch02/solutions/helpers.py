from __future__ import annotations

from typing import Any, Callable

from ragkit import Hit, mrr, recall_at_k

KINDS = ["event", "figure", "paraphrase", "all"]


def by_kind(search: Callable[[str], list[Hit]], questions: list[dict[str, Any]]) -> str:
    """'recall@5 / MRR' for each question kind, as one table row."""
    cells = []
    for kind in KINDS:
        qs = [q for q in questions if kind in (q["kind"], "all")]
        results = [search(q["question"]) for q in qs]
        recall = sum(recall_at_k(h, q) for h, q in zip(results, qs)) / len(qs)
        rank = sum(mrr(h, q) for h, q in zip(results, qs)) / len(qs)
        cells.append(f"{recall:.2f} / {rank:.2f}")
    return "".join(f"{c:>14s}" for c in cells)


HEADER = "".join(f"{k:>14s}" for k in KINDS)
