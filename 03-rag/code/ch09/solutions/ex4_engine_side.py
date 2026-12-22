"""Exercise 4: the cheap alternative, with no model call: a synonym list and typo tolerance in the search step.

Run from the code/ folder:  python -m ch09.solutions.ex4_engine_side

This is what a search engine such as Typesense does inside the server. Each
query word within one edit of exactly one indexed word is corrected to it,
and words on a hand-written synonym list are expanded.
"""

from ragkit import Hit, terms

from ..retrievers import Retrievers
from ..search import Question, load_jsonl, shared_questions, table

SYNONYMS = [
    {"sell", "sold", "sales", "revenue", "turnover"},
    {"workforce", "employees", "headcount", "staff"},
    {"q1", "first"}, {"q2", "second"}, {"q3", "third"}, {"q4", "fourth"},
    {"gm", "gross"}, {"rev", "revenue"},
]


def within_one_edit(a: str, b: str) -> bool:
    if abs(len(a) - len(b)) > 1 or a == b:
        return a == b
    if len(a) > len(b):
        a, b = b, a
    i = 0
    while i < len(a) and a[i] == b[i]:
        i += 1
    if len(a) == len(b):  # one substitution, or one swap of neighbours
        return a[i + 1:] == b[i + 1:] or (a[i:i + 2] == b[i:i + 2][::-1] and a[i + 2:] == b[i + 2:])
    return a[i:] == b[i + 1:]  # one insertion


def normalise(r: Retrievers, query: str) -> str:
    vocabulary = r.kv.index.doc_freq
    out: list[str] = []
    for word in terms(query):
        if word not in vocabulary and len(word) >= 4 and not word.isdigit():  # short words and numbers: no typo correction
            close = [v for v in vocabulary if within_one_edit(word, v)]
            if len(close) == 1:
                word = close[0]
        out.append(word)
        for group in SYNONYMS:
            if word in group:
                out.extend(sorted(group - {word}))
    return " ".join(out)


def engine_side(r: Retrievers, q: Question) -> list[Hit]:
    return r.kv.search(normalise(r, q["question"]))


def main() -> None:
    r = Retrievers()
    for text in ("Vintra gross margn Q1 2025", "How much did Brenna sell in Q2 2025?", "Kaldera headcount EOY 2025"):
        print(f"{text!r} -> {normalise(r, text)!r}")
    print()
    questions = shared_questions() + load_jsonl("messy.jsonl")
    print(table([("baseline (BM25)", r.baseline), ("synonyms + typo tolerance", lambda q: engine_side(r, q)),
                 ("rewrite (model)", r.rewritten), ("expansion (model)", r.expanded)], questions,
                ["event", "figure", "paraphrase", "messy"]))


if __name__ == "__main__":
    main()
