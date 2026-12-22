"""Exercise 3: select by token budget instead of by a fixed number of clauses.

Run from the code/ folder:  python -m ch06.solutions.ex3_pack_to_budget
"""

from __future__ import annotations

from common import estimate_tokens

from ..compare import evaluate, single
from ..context import ABSTAIN, QUOTE_FIRST, SYSTEM, render, select_clauses
from ..contract import Clause, load_clauses, load_questions


def pack(clauses: list[Clause], question: str, budget_tokens: int) -> list[Clause]:
    """Take clauses in order of relevance until the next one would not fit."""
    ranked = [select_clauses(clauses, question, k=n) for n in range(1, len(clauses) + 1)]
    chosen: list[Clause] = []
    for candidates in ranked:  # each list adds exactly one clause to the one before
        if estimate_tokens(render(candidates)) > budget_tokens:
            break
        chosen = candidates
    return chosen


def packed(clauses: list[Clause], question: str, budget_tokens: int) -> tuple[str, str]:
    chosen = pack(clauses, question, budget_tokens)
    return SYSTEM, f"{render(chosen)}\n\n{QUOTE_FIRST}\n{ABSTAIN}\n\nQuestion: {question}"


def main() -> None:
    clauses, questions = load_clauses(), load_questions()
    print(f"{'budget':>7}{'clauses/q':>11}{'correct':>9}{'abstain':>9}{'in tok/q':>10}")
    for budget in (400, 800, 1200, 1600):
        counts = [len(pack(clauses, q["question"], budget)) for q in questions]
        t = evaluate(single(lambda q, b=budget: packed(clauses, q, b)), questions)
        print(
            f"{budget:>7}{sum(counts) / len(counts):>11.1f}{t.count('correct'):>6}/{len(questions)}"
            f"{t.count('abstained'):>9}{t.input_tokens // len(questions):>10,}"
        )


if __name__ == "__main__":
    main()
