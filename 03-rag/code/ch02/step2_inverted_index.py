"""Step 2: an inverted index, and what it saves.

Run from the code/ folder:  python -m ch02.step2_inverted_index
"""

from __future__ import annotations

from ragkit import chunk_corpus, load_corpus, load_questions

from .search import InvertedIndex


def main() -> None:
    chunks = chunk_corpus(load_corpus())
    index = InvertedIndex(chunks)
    print(f"{len(chunks)} chunks, {len(index.postings)} distinct terms, {sum(index.lengths)} term occurrences\n")

    for term in ["strike", "renavix", "turnover", "margin", "2025"]:
        posting = index.postings.get(term, {})
        shown = ", ".join(f"{chunks[i].id} x{tf}" for i, tf in list(posting.items())[:3])
        print(f"{term:9s} in {len(posting):3d} chunks: {shown}{', ...' if len(posting) > 3 else ''}")

    query = "warehouse strike"
    print(f"\nAND query {query!r}:", [chunks[i].id for i in index.match_all(query)])
    query = "Brenna strike walkout"
    print(f"AND query {query!r}:", [chunks[i].id for i in index.match_all(query)])

    touched = [len(index.candidates(q["question"])) for q in load_questions()]
    print(f"\nchunks that contain at least one query term, over the 48 questions: "
          f"min {min(touched)}, mean {sum(touched) / len(touched):.0f}, max {max(touched)} of {len(chunks)}")
    rare = [len(index.candidates(q)) for q in ["Renavix", "Tessmar Pumpen", "Fjellvind"]]
    print(f"for the one-name queries Renavix, Tessmar Pumpen, Fjellvind: {rare}")


if __name__ == "__main__":
    main()
