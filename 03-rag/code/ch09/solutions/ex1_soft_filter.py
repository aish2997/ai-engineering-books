"""Exercise 1: use an inferred filter as a boost instead of a hard filter.

Run from the code/ folder:  python -m ch09.solutions.ex1_soft_filter

Stated filters (company, an explicit quarter) stay hard. An inferred quarter
becomes a second, filtered search whose results are fused with the unfiltered
ones, so a wrong guess costs a little rank and never removes the right chunk.
"""

from ragkit import Hit

from ..retrievers import CORPUS_QUARTERS, POOL, Retrievers
from ..search import Question, rrf, shared_questions, table
from ..steps import extract_filters


def soft_filter(r: Retrievers, q: Question) -> list[Hit]:
    hard = r.safe_where(q["question"])
    raw = extract_filters(r.m.filters, q["question"])
    base = r.kv.search(q["question"], POOL, hard) or r.kv.search(q["question"], POOL)
    if "quarter" in (raw.get("inferred") or []) and raw.get("quarter") in CORPUS_QUARTERS:
        boosted = r.kv.search(q["question"], POOL, {**hard, "quarter": raw["quarter"]})
        return rrf([base, boosted])
    return base[:5]


def main() -> None:
    r = Retrievers()
    print(table([("baseline (BM25)", r.baseline), ("filters, strict", r.strict_filter), ("filters, safe", r.safe_filter),
                 ("filters, soft", lambda q: soft_filter(r, q))], shared_questions(), ["event", "figure", "paraphrase"]))


if __name__ == "__main__":
    main()
