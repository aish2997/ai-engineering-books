"""Step 6: Kvartal's first search box. Where keyword search wins and where it fails.

Run from the code/ folder:  python -m ch02.step6_case
"""

from __future__ import annotations

from ragkit import BM25Index, chunk_corpus, load_corpus, terms


def show(index: BM25Index, query: str, k: int = 3) -> None:
    print(f"search: {query}")
    weights = "  ".join(f"{t} (df {index.doc_freq.get(t, 0)}, idf {index.idf(t):.2f})" for t in terms(query))
    print(f"  terms: {weights}")
    for rank, hit in enumerate(index.search(query, k=k), start=1):
        print(f"  {rank}. {hit.score:5.2f}  {hit.chunk.id:34s} {hit.chunk.text[:58]}...")
    print()


def main() -> None:
    index = BM25Index(chunk_corpus(load_corpus()))
    print("--- exact names, codes and numbers ---\n")
    for query in ["Renavix", "Tessmar Pumpen", "dividend SEK 6.25", "320 GWh"]:
        show(index, query, k=2)
    print("--- the analyst's question ---\n")
    show(index, "How much did Brenna sell in Q2 2025?", k=5)
    print("--- the same question in the report's words ---\n")
    show(index, "Brenna turnover second quarter 2025")


if __name__ == "__main__":
    main()
