"""Exercise 3: compare two retrievers question by question, not only by average.

Run from the code/ folder:  python -m ch03.solutions.ex3_compare_models
"""

from __future__ import annotations

from ragkit import BM25Index, VectorIndex, chunk_corpus, load_corpus, recall_at_k

from ch03.evaluate import Index, answerable
from ch03.real_model import BGE_SMALL, STEmbedder


def found(index: Index, k: int = 5) -> set[str]:
    return {q["id"] for q in answerable() if recall_at_k(index.search(q["question"], k=k), q, k)}


if __name__ == "__main__":
    chunks = chunk_corpus(load_corpus())
    keyword = found(BM25Index(chunks))
    vector = found(VectorIndex(chunks, STEmbedder(BGE_SMALL)))
    by_id = {q["id"]: q for q in answerable()}
    print(f"found by both: {len(keyword & vector)}   by neither: {len(set(by_id) - keyword - vector)}")
    for name, only in [("keyword search only", keyword - vector), ("vector search only", vector - keyword)]:
        print(f"\nfound by {name}: {len(only)}")
        for qid in sorted(only):
            print(f"  [{by_id[qid]['kind']:10s}] {by_id[qid]['question']}")
    print(f"\nfound by at least one: {len(keyword | vector)} of {len(by_id)}")
