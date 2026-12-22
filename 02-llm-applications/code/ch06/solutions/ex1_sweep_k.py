"""Exercise 1: how many clauses should selection keep?

Run from the code/ folder:  python -m ch06.solutions.ex1_sweep_k
"""

from __future__ import annotations

from ..compare import evaluate, single
from ..context import selected
from ..contract import load_clauses, load_questions


def main() -> None:
    clauses, questions = load_clauses(), load_questions()
    print(f"{'k':>2}{'correct':>9}{'abstain':>9}{'wrong':>7}{'in tok/q':>10}{'$/1,000 q':>11}")
    for k in range(1, 7):
        t = evaluate(single(lambda q, k=k: selected(clauses, q, k=k)), questions)
        print(
            f"{k:>2}{t.count('correct'):>6}/{len(questions)}{t.count('abstained'):>9}{t.count('wrong'):>7}"
            f"{t.input_tokens // len(questions):>10,}{t.cost_per_1000:>11.2f}"
        )


if __name__ == "__main__":
    main()
