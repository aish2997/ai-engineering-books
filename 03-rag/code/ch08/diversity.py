"""Near-identical chunks crowd the top of a ranking; MMR spreads it out.

Run from code/:  python -m ch08.diversity
"""

from ragkit import VectorIndex, chunk_corpus, load_corpus

from .measure import HEADER, NOTE, evaluate
from .mmr import dot, mmr

QUESTION = "How much did Kaldera sell in Q4 2025?"
RIGHT = "KALD-2025-Q4#highlights-1"


def main() -> None:
    chunks = chunk_corpus(load_corpus())
    index = VectorIndex(chunks)  # toy embedder; MMR needs chunk vectors and this index has them
    vectors = {c.id: v for c, v in zip(index.chunks, index.vectors)}
    candidates = index.search(QUESTION, k=20)
    query = index.embedder.embed([QUESTION])[0]

    print(QUESTION)
    for lam in (1.0, 0.8):
        picked = mmr(query, candidates, vectors, k=5, lam=lam)
        label = "plain top 5 (lambda = 1.0)" if lam == 1.0 else f"MMR, lambda = {lam}"
        print(f"\n{label}")
        for hit in picked:
            print(f"  {hit.score:.3f}  {hit.chunk.id}{'  <- right' if hit.chunk.id == RIGHT else ''}")
        closest = max(dot(vectors[a.chunk.id], vectors[b.chunk.id]) for a in picked for b in picked if a is not b)
        print(f"  -> {len({h.chunk.section for h in picked})} different sections; most similar pair: cosine {closest:.2f}")

    print("\nthe single-fact questions, vector search top 20 then MMR to 5\n" + HEADER)
    for lam in (1.0, 0.9, 0.8, 0.7, 0.5):
        scores = evaluate(f"lambda = {lam}", lambda q: mmr(index.embedder.embed([q])[0], index.search(q, k=20), vectors, k=5, lam=lam))
        print(scores.row())
    print(NOTE)
    print("(MMR returns only 5 results here, so R@20 equals R@5)")


if __name__ == "__main__":
    main()
