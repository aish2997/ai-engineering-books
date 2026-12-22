"""Exercise 1: check only that the cited clause numbers exist.

Run from code/: python -m ch10.solutions.ex1_clause_numbers
"""

import re

from ch10.before_after import grade
from ch10.lexa import NAIVE, ask_plain, lexa_model, load_questions
from ch10.verify import load_contract, split_clauses


def cited_clauses(answer: str) -> list[str]:
    return re.findall(r"\b(\d+\.\d+)\b(?!%)", answer)


def main() -> None:
    contract, model = load_contract(), lexa_model()
    clauses = split_clauses(contract)
    caught, missed = [], []
    for q in load_questions():
        outcome = ask_plain(model, NAIVE, contract, q.question)
        if grade(q, outcome) != "unsupported":
            continue
        cited = cited_clauses(outcome.answer)
        missing = [c for c in cited if c not in clauses]
        (caught if missing else missed).append(q.id)
        print(f"{q.id} cites {', '.join(cited) or 'nothing'}: " + (f"clause {', '.join(missing)} does not exist" if missing else "every cited clause exists"))
    print(f"\ncaught by the clause-number check: {', '.join(caught)}")
    print(f"not caught: {', '.join(missed)}")
    print("A real clause number proves nothing about what the clause says. Check the words.")


if __name__ == "__main__":
    main()
