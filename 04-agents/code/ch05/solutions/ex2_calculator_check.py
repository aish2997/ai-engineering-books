"""Exercise 2: extend the verifier so every margin must come from the calculator.

Run from the code/ folder:  python -m ch05.solutions.ex2_calculator_check
"""

from typing import Sequence

from common import Message

from ..analyst import calcs_in, lookups_in, margin_expression, parse_report, verify
from ..kvartal import KvartalWorld
from ..run_no_plan import run_naive
from ..run_todo import run_with_todos


def verify_strict(text: str, messages: Sequence[Message]) -> list[str]:
    problems = verify(text, messages)
    report = parse_report(text)
    if report is None:
        return problems
    looked_up, calcs = lookups_in(messages), calcs_in(messages)
    for ticker, row in report["margins"].items():
        for q in row:
            if (ticker, q) in looked_up and margin_expression(*looked_up[(ticker, q)]) not in calcs:
                problems.append(f"{ticker} {q}: no calculate call for {margin_expression(*looked_up[(ticker, q)])}")
    return problems


def main() -> None:
    naive = run_naive(KvartalWorld())
    planned, _ = run_with_todos(KvartalWorld())
    print(f"no-plan agent:  {len(verify(naive.final, naive.messages))} problems with verify, {len(verify_strict(naive.final, naive.messages))} with verify_strict")
    print(f"to-do agent:    {len(verify(planned.final, planned.messages))} problems with verify, {len(verify_strict(planned.final, planned.messages))} with verify_strict")
    print("example:", verify_strict(naive.final, naive.messages)[2])


if __name__ == "__main__":
    main()
