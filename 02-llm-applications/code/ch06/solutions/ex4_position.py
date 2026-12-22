"""Exercise 4: move the clause that holds the answer through the contract.

Run from the code/ folder:  python -m ch06.solutions.ex4_position
"""

from __future__ import annotations

from ..context import documents_first
from ..contract import Clause, load_clauses, load_questions
from ..reader import grade, reader_model


def as_text(clauses: list[Clause]) -> str:
    return "\n\n".join(f"{c.number}. {c.title}\n\n{c.text}" for c in clauses)


def main() -> None:
    clauses = load_clauses()
    item = load_questions()[0]  # needs clause 13; clause 3 is the look-alike
    termination = next(c for c in clauses if c.number == 13)
    others = [c for c in clauses if c.number != 13]
    model = reader_model()
    print("Clause 13 placed after n other clauses, whole contract, question last:")
    row = []
    for n in range(len(others) + 1):
        reordered = others[:n] + [termination] + others[n:]
        system, prompt = documents_first(as_text(reordered), item["question"])
        row.append("Y" if grade(item, model.complete(prompt, system=system)) == "correct" else ".")
    print("  n = 0" + " " * 19 + "24")
    print("      " + "".join(row))


if __name__ == "__main__":
    main()
