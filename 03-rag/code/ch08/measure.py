"""Measure a search function on the shared questions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

from ragkit import Hit, load_questions, mrr, recall_at_k

KINDS = ["figure", "event", "paraphrase"]
DEPTH = 50
Search = Callable[[str], Sequence[Hit]]  # query -> ranking, at least DEPTH long where possible


@dataclass
class Scores:
    name: str
    recall: dict[int, float]  # k -> recall@k over the 45 answerable questions
    mrr: float
    found_at_5: dict[str, int]  # question kind -> how many found in the top 5

    def row(self) -> str:
        kinds = "".join(f"{self.found_at_5[kind]:>7d}" for kind in KINDS)
        return (f"{self.name:34s}{self.recall[1]:>6.2f}{self.recall[3]:>6.2f}{self.recall[5]:>6.2f}"
                f"{self.recall[20]:>6.2f}{self.mrr:>6.2f}{kinds}")


HEADER = f"{'':34s}{'R@1':>6s}{'R@3':>6s}{'R@5':>6s}{'R@20':>6s}{'MRR':>6s}{'figure':>7s}{'event':>7s}{'paraph':>7s}"
NOTE = "(R@k = recall@k over 45 answerable questions; last three columns = found in top 5, of 10 / 20 / 15)"


def answerable() -> list[dict[str, Any]]:
    return [q for q in load_questions() if q["doc_id"]]


def evaluate(name: str, search: Search, questions: Sequence[dict[str, Any]] | None = None) -> Scores:
    questions = list(questions) if questions is not None else answerable()
    rankings = [list(search(q["question"])) for q in questions]
    n = len(questions)
    recall = {k: sum(recall_at_k(r, q, k) for r, q in zip(rankings, questions)) / n for k in (1, 3, 5, 20)}
    found = {kind: sum(int(recall_at_k(r, q, 5)) for r, q in zip(rankings, questions) if q["kind"] == kind) for kind in KINDS}
    return Scores(name, recall, sum(mrr(r, q) for r, q in zip(rankings, questions)) / n, found)
