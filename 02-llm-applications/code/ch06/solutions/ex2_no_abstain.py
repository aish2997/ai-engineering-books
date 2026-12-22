"""Exercise 2: remove the abstain instruction and see what a missing clause turns into.

Run from the code/ folder:  python -m ch06.solutions.ex2_no_abstain
"""

from __future__ import annotations

from ..context import ABSTAIN, selected
from ..contract import load_clauses, load_questions
from ..reader import final_answer, grade, reader_model


def main() -> None:
    clauses = load_clauses()
    item = load_questions()[9]  # q10: selection with k=3 misses clause 13
    model = reader_model()
    print("Q:", item["question"])
    for label, strip in (("with the abstain instruction", False), ("without it", True)):
        system, prompt = selected(clauses, item["question"], k=3)
        if strip:
            prompt = prompt.replace(ABSTAIN + "\n", "")
        reply = model.complete(prompt, system=system)
        print(f"--- {label}: {grade(item, reply)}")
        print(final_answer(reply.text))


if __name__ == "__main__":
    main()
