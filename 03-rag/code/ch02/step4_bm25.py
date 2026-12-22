"""Step 4: BM25, what k1 and b do, and the same query again.

Run from the code/ folder:  python -m ch02.step4_bm25
"""

from __future__ import annotations

from ragkit import BM25Index, chunk_corpus, load_corpus

from .search import InvertedIndex, search_bm25, tf_part

QUERY = "What was Kaldera's gross margin in the first quarter of 2025?"


def main() -> None:
    print("The term-frequency part of the score, for a chunk of average length:")
    print(f"{'tf':>4s} {'TF-IDF':>7s} {'k1=0':>6s} {'k1=1.5':>7s} {'k1=3':>6s}")
    for tf in [1, 2, 3, 5, 10]:
        row = "".join(f"{tf_part(tf, 100, 100.0, k1=k1):7.2f}" for k1 in [0.0, 1.5, 3.0])
        print(f"{tf:4d} {tf:7d}{row}")

    print("\nThe same part for tf=2 (k1=1.5), by chunk length relative to the average:")
    print(f"{'length':>8s} {'b=0':>6s} {'b=0.75':>7s} {'b=1':>6s}")
    for ratio in [0.5, 1.0, 2.0, 4.0]:
        row = "".join(f"{tf_part(2, int(100 * ratio), 100.0, b=b):7.2f}" for b in [0.0, 0.75, 1.0])
        print(f"{ratio:7.1f}x{row}")

    chunks = chunk_corpus(load_corpus())
    index = InvertedIndex(chunks)
    print(f"\nBM25 top 5 for: {QUERY}")
    for rank, hit in enumerate(search_bm25(index, QUERY, k=5), start=1):
        print(f"{rank}. {hit.score:5.2f}  {hit.chunk.id}")

    # The shared BM25Index scores every chunk in a loop; ours walks the postings. Same ranking.
    shared = BM25Index(chunks).search(QUERY, k=5)
    same = [h.chunk.id for h in shared] == [h.chunk.id for h in search_bm25(index, QUERY, k=5)]
    print(f"\nsame top 5 as ragkit.BM25Index: {same}")


if __name__ == "__main__":
    main()
