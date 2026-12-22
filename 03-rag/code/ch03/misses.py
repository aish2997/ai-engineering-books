"""What a real model retrieves when it misses: right company, wrong quarter.

Run from the code/ folder:  python -m ch03.misses
"""

from __future__ import annotations

from collections import Counter

from ragkit import VectorIndex, chunk_corpus, is_relevant, load_corpus

from ch03.evaluate import Index, answerable
from ch03.real_model import BGE_SMALL, MINILM, STEmbedder


def classify_misses(index: Index, k: int = 5) -> Counter[str]:
    """For each question with no relevant chunk in the top k, describe the top hit."""
    kinds: Counter[str] = Counter()
    for q in answerable():
        hits = index.search(q["question"], k=k)
        if any(is_relevant(h.chunk, q) for h in hits):
            continue
        top = hits[0].chunk
        ticker, _, quarter = q["doc_id"].split("-")
        if top.meta["ticker"] != ticker:
            kinds["wrong company"] += 1
        elif top.meta["quarter"] != quarter:
            kinds["right company, wrong quarter"] += 1
        else:
            kinds["right report, wrong section"] += 1
    return kinds


def main() -> None:
    chunks = chunk_corpus(load_corpus())
    indexes = {name: VectorIndex(chunks, STEmbedder(name)) for name in (MINILM, BGE_SMALL)}
    for name, index in indexes.items():
        misses = classify_misses(index)
        print(f"{name}: {sum(misses.values())} of 45 questions missed at k=5")
        for kind, count in misses.most_common():
            print(f"  {count:2d}  top hit is from the {kind}")

    bge = indexes[BGE_SMALL]
    question = next(
        q for q in answerable()
        if q["kind"] == "paraphrase" and not any(is_relevant(h.chunk, q) for h in bge.search(q["question"], k=5))
    )
    print(f"\n{question['question']}   (answer is in {question['doc_id']}, {question['section']})")
    for hit in bge.search(question["question"], k=5):
        mark = "<-- relevant" if is_relevant(hit.chunk, question) else ""
        print(f"  {hit.score:.3f}  {hit.chunk.id:36s} {mark}")


if __name__ == "__main__":
    main()
