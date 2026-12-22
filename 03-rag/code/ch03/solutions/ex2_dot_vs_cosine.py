"""Exercise 2: on vectors that are not normalised, dot product favours long chunks.

Run from the code/ folder:  python -m ch03.solutions.ex2_dot_vs_cosine
"""

from __future__ import annotations

from ragkit import chunk_corpus, load_corpus, searchable

from ch03.evaluate import answerable
from ch03.tiny import cosine, dot, embed_counts

if __name__ == "__main__":
    chunks = chunk_corpus(load_corpus())
    vectors = [embed_counts(searchable(c)) for c in chunks]  # raw counts, not length 1
    lengths = [len(searchable(c).split()) for c in chunks]
    top_len = {"dot": [], "cosine": []}
    different = 0
    questions = answerable()
    for q in questions:
        qv = embed_counts(q["question"])
        by_dot = max(range(len(chunks)), key=lambda i: dot(qv, vectors[i]))
        by_cos = max(range(len(chunks)), key=lambda i: cosine(qv, vectors[i]))
        top_len["dot"].append(lengths[by_dot])
        top_len["cosine"].append(lengths[by_cos])
        different += by_dot != by_cos
    print(f"average chunk length in the corpus: {sum(lengths) / len(lengths):.0f} words")
    for name, values in top_len.items():
        print(f"average length of the top hit by {name:7s}: {sum(values) / len(values):.0f} words")
    print(f"the two measures disagree on the top hit for {different} of {len(questions)} questions")
