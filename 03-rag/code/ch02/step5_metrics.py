"""Step 5: measure search on the labelled questions, by kind.

Run from the code/ folder:  python -m ch02.step5_metrics
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable

from ragkit import BM25Index, Hit, chunk_corpus, load_corpus, load_questions, mrr, recall_at_k

from .search import InvertedIndex, ndcg_at_k, precision_at_k, search_tfidf

KINDS = ["event", "figure", "paraphrase", "all"]
Search = Callable[[str, int], list[Hit]]


def evaluate(search: Search, questions: list[dict[str, Any]], k: int = 5) -> dict[str, dict[str, float]]:
    """Mean of each metric per question kind, plus "all"."""
    rows: dict[str, list[dict[str, float]]] = defaultdict(list)
    for q in questions:
        hits = search(q["question"], k)
        scores = {
            "recall@5": recall_at_k(hits, q, k),
            "precision@5": precision_at_k(hits, q, k),
            "MRR": mrr(hits, q),
            "nDCG@5": ndcg_at_k(hits, q, k),
        }
        rows[q["kind"]].append(scores)
        rows["all"].append(scores)
    return {kind: {m: sum(r[m] for r in rs) / len(rs) for m in rs[0]} for kind, rs in rows.items()}


def report(name: str, result: dict[str, dict[str, float]], counts: dict[str, int]) -> None:
    print(name)
    print(f"  {'kind':11s} {'n':>3s} {'recall@5':>9s} {'precision@5':>12s} {'MRR':>6s} {'nDCG@5':>7s}")
    for kind in KINDS:
        r = result[kind]
        print(f"  {kind:11s} {counts[kind]:3d} {r['recall@5']:9.2f} {r['precision@5']:12.2f} {r['MRR']:6.2f} {r['nDCG@5']:7.2f}")


def main() -> None:
    chunks = chunk_corpus(load_corpus())
    questions = [q for q in load_questions() if q["doc_id"]]  # the 45 with an answer in the corpus
    counts = {kind: sum(q["kind"] == kind for q in questions) for kind in KINDS} | {"all": len(questions)}

    q = next(q for q in questions if q["id"] == "BREN-2025-Q3-event")
    hits = BM25Index(chunks).search(q["question"], k=5)
    print(f"Q: {q['question']}\n   relevant: {q['doc_id']}, section {q['section']!r}")
    for rank, hit in enumerate(hits, start=1):
        mark = "<- relevant" if hit.chunk.doc_id == q["doc_id"] and hit.chunk.section == q["section"] else ""
        print(f"   {rank}. {hit.score:5.2f}  {hit.chunk.id:38s} {mark}")
    print(f"   recall@5 {recall_at_k(hits, q):.0f}   precision@5 {precision_at_k(hits, q):.1f}   "
          f"MRR {mrr(hits, q):.2f}   nDCG@5 {ndcg_at_k(hits, q):.2f}\n")

    inverted = InvertedIndex(chunks)
    report("TF-IDF", evaluate(lambda query, k: search_tfidf(inverted, query, k), questions), counts)
    print()
    bm25 = BM25Index(chunks)
    report("BM25 (ragkit.BM25Index, k1=1.5, b=0.75)", evaluate(bm25.search, questions), counts)


if __name__ == "__main__":
    main()
