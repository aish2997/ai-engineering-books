"""Step 3: term frequency, document frequency, IDF, and TF-IDF ranking.

Run from the code/ folder:  python -m ch02.step3_tfidf
"""

from __future__ import annotations

from ragkit import chunk_corpus, load_corpus, terms

from .search import InvertedIndex, idf_plain, search_tfidf

QUERY = "What was Kaldera's gross margin in the first quarter of 2025?"


def main() -> None:
    chunks = chunk_corpus(load_corpus())
    index = InvertedIndex(chunks)
    n = len(chunks)

    print(f"query terms: {terms(QUERY)}\n")
    print(f"{'term':10s} {'df':>4s} {'idf = ln(N/df)':>15s}")
    for term in terms(QUERY):
        print(f"{term:10s} {index.df(term):4d} {idf_plain(n, index.df(term)):15.2f}")

    print("\nTF-IDF top 5:")
    for rank, hit in enumerate(search_tfidf(index, QUERY, k=5), start=1):
        i = chunks.index(hit.chunk)
        counts = {t: index.postings[t].get(i, 0) for t in terms(QUERY)}
        tf = " ".join(f"{t} x{c}" for t, c in counts.items() if c and index.df(t) < n)
        print(f"{rank}. {hit.score:5.2f}  {hit.chunk.id:37s} {index.lengths[i]:3d} terms   {tf}")


if __name__ == "__main__":
    main()
