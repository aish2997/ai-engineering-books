"""Exercise 2: remove invented specifics from the hypothetical answer before searching with it.

Run from the code/ folder:  python -m ch09.solutions.ex2_hyde_guard

Numbers in a hypothetical answer are guesses. Dropping every number that is
not also in the question keeps the vocabulary benefit and removes the
collision with another report's figure. It does nothing about a wrong word
("net sales" for a company that says "turnover").
"""

import re

from ragkit import Hit

from ..retrievers import Retrievers
from ..search import Question, shared_questions, table
from ..steps import hypothetical

NUMBER = re.compile(r"\d[\d,.]*")


def strip_invented_numbers(hypo: str, question: str) -> str:
    stated = set(NUMBER.findall(question))
    return NUMBER.sub(lambda m: m.group(0) if m.group(0).rstrip(".,") in stated else " ", hypo)


def guarded_hyde(r: Retrievers, q: Question) -> list[Hit]:
    return r.kv.search(strip_invented_numbers(hypothetical(r.m.hyde, q["question"]), q["question"]))


def main() -> None:
    r = Retrievers()
    q = "What was Nordholm's gross margin in the first quarter of 2025?"
    print("before:", hypothetical(r.m.hyde, q))
    print("after: ", strip_invented_numbers(hypothetical(r.m.hyde, q), q), "\n")
    print(table([("baseline (BM25)", r.baseline), ("HyDE", r.hyde), ("HyDE, numbers stripped", lambda x: guarded_hyde(r, x))],
                shared_questions(), ["event", "figure", "paraphrase"]))


if __name__ == "__main__":
    main()
