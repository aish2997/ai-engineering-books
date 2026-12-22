"""Two design decisions measured on the 25 questions: the prompt version and the context layout."""

from __future__ import annotations

from .evaluate import Report, run_questions
from .qa import ask
from .scripted import scripted
from .simulated import LARGE, SimClock, SimModel


def run(**settings: object) -> Report:
    clock = SimClock()
    model = SimModel(scripted("large"), LARGE, clock)
    return run_questions(lambda c, q, ledger: ask(model, c, q, ledger=ledger, **settings), clock)


def row(label: str, r: Report) -> str:
    n = len(r.grades)
    return (f"{label:<28}{r.count('correct'):>3}/{n}{r.count('wrong answer'):>7}{r.count('wrong abstention'):>7}{r.calls:>7}"
            f"{r.input_tokens:>10,}{r.cached_tokens:>9,}{r.usd / n * 1000:>9.2f}")


if __name__ == "__main__":
    head = f"{'':<28}{'correct':>6}{'wrong':>7}{'wrong':>7}{'calls':>7}{'input':>10}{'cached':>9}{'$ per':>9}\n" \
           f"{'':<28}{'':>6}{'answer':>7}{'abst.':>7}{'':>7}{'tokens':>10}{'tokens':>9}{'1,000 q':>9}"
    print("Prompt version (large model, selected clauses, widen on abstain)\n" + head)
    print(row("qa@v1", run(version="v1", mode="selected")))
    print(row("qa@v2", run(version="v2", mode="selected")))
    print("\nContext layout (large model, qa@v2)\n" + head)
    print(row("full contract", run(mode="full")))
    print(row("selected, no widening", run(mode="selected", widen=False)))
    print(row("selected, widen on abstain", run(mode="selected")))
