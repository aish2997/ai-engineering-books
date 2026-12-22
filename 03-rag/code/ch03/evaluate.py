"""Measure any index on the shared question set, by question kind.

Run from the code/ folder:  python -m ch03.evaluate
"""

from __future__ import annotations

from typing import Any, Protocol, Sequence

from common.embed import ToyEmbedder
from ragkit import BM25Index, Hit, VectorIndex, chunk_corpus, load_corpus, load_questions, mrr, recall_at_k

KINDS = ["event", "figure", "paraphrase"]


class Index(Protocol):
    def search(self, query: str, k: int = 5) -> list[Hit]: ...


def answerable() -> list[dict[str, Any]]:
    return [q for q in load_questions() if q["doc_id"]]


def evaluate(index: Index, questions: Sequence[dict[str, Any]], k: int = 5) -> dict[str, tuple[int, float, float]]:
    """For each kind and for "all": (number of questions, recall@k, MRR)."""
    scores: dict[str, list[tuple[float, float]]] = {kind: [] for kind in KINDS + ["all"]}
    for q in questions:
        hits = index.search(q["question"], k=k)
        pair = (recall_at_k(hits, q, k), mrr(hits, q))
        scores[q["kind"]].append(pair)
        scores["all"].append(pair)
    return {
        kind: (len(pairs), sum(r for r, _ in pairs) / len(pairs), sum(m for _, m in pairs) / len(pairs))
        for kind, pairs in scores.items()
    }


def print_table(rows: Sequence[tuple[str, dict[str, tuple[int, float, float]]]]) -> None:
    """One line per index: recall@5 for each kind, then overall recall@5 and MRR."""
    counts = rows[0][1]
    header = "".join(f"{kind + ' (' + str(counts[kind][0]) + ')':>17s}" for kind in KINDS)
    print(f"{'recall@5':34s}{header}{'all (45)':>11s}{'MRR':>7s}")
    for name, result in rows:
        cells = "".join(f"{result[kind][1]:17.2f}" for kind in KINDS)
        print(f"{name:34s}{cells}{result['all'][1]:11.2f}{result['all'][2]:7.2f}")


def main() -> None:
    chunks = chunk_corpus(load_corpus())
    questions = answerable()
    print(f"{len(chunks)} chunks, {len(questions)} answerable questions\n")
    print_table(
        [
            ("keyword (BM25)", evaluate(BM25Index(chunks), questions)),
            ("toy vectors, no synonym list", evaluate(VectorIndex(chunks, ToyEmbedder(use_concepts=False)), questions)),
            ("toy vectors, synonym list", evaluate(VectorIndex(chunks, ToyEmbedder()), questions)),
        ]
    )


if __name__ == "__main__":
    main()
