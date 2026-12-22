"""Exercise 3: reject a decomposition whose sub-questions do not stand alone.

Run from the code/ folder:  python -m ch09.solutions.ex3_check_subquestions

A sub-question that names no company cannot be searched on its own in this
corpus. If any sub-question fails that check, search with the original
question instead.
"""

from ragkit import Hit

from ..retrievers import POOL, Retrievers
from ..search import Question, interleave, load_jsonl, shared_questions, table
from ..steps import COMPANIES, decompose


def stands_alone(sub: str) -> bool:
    return any(name in sub.lower() for name in COMPANIES)


def checked_decomposition(r: Retrievers, q: Question) -> list[Hit]:
    subs = decompose(r.m.decomposer, q["question"])
    if len(subs) < 2 or not all(stands_alone(sub) for sub in subs):
        return r.kv.search(q["question"])
    return interleave([r.kv.search(sub, POOL) for sub in subs])


def main() -> None:
    r = Retrievers()
    print(decompose(r.m.decomposer, "Which customer signed a long-term electricity contract with Solvik, and for how much energy?"), "\n")
    questions = shared_questions() + load_jsonl("comparisons.jsonl")
    print(table([("baseline (BM25)", r.baseline), ("decomposition", r.decomposed),
                 ("decomposition, checked", lambda q: checked_decomposition(r, q))], questions, ["event", "comparison"]))


if __name__ == "__main__":
    main()
