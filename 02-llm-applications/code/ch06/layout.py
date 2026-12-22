"""How much of the prompt two different questions share, for each layout.

Run from the code/ folder:  python -m ch06.layout
"""

from __future__ import annotations

from os.path import commonprefix

from common import estimate_tokens

from .context import documents_first, question_first, selected
from .contract import load_clauses, load_questions, load_text


def shared_prefix_tokens(a: tuple[str, str], b: tuple[str, str]) -> tuple[int, int]:
    """Tokens in the identical opening stretch of two requests, and tokens in the first request.

    The system prompt comes before the user message in what the model reads.
    """
    first, second = a[0] + a[1], b[0] + b[1]
    return estimate_tokens(commonprefix([first, second])), estimate_tokens(first)


def main() -> None:
    contract, clauses = load_text(), load_clauses()
    q1, q2 = (q["question"] for q in load_questions()[:2])
    layouts = {
        "whole contract, question first": question_first,
        "whole contract, question last": documents_first,
    }
    print(f"{'layout':<34}{'request':>9}{'shared prefix':>15}{'share':>8}")
    for name, build in layouts.items():
        shared, total = shared_prefix_tokens(build(contract, q1), build(contract, q2))
        print(f"{name:<34}{total:>9,}{shared:>15,}{shared / total:>8.0%}")
    shared, total = shared_prefix_tokens(selected(clauses, q1), selected(clauses, q2))
    print(f"{'3 selected clauses':<34}{total:>9,}{shared:>15,}{shared / total:>8.0%}")


if __name__ == "__main__":
    main()
