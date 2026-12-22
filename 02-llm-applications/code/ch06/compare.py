"""Measure every context design on the same 12 questions.

Run from the code/ folder:  python -m ch06.compare
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from common import Reply
from common.llm import Model

from .context import documents_first, question_first, selected
from .contract import Clause, load_clauses, load_questions, load_text
from .reader import grade, reader_model

# USD per million tokens for claude-opus-5-5, from
# https://platform.claude.com/docs/en/about-claude/pricing (checked 1 December 2026).
INPUT_PRICE, OUTPUT_PRICE = 4.00, 20.00


@dataclass
class Outcome:
    verdict: str
    replies: list[Reply]  # one, or two when a fallback call was made


@dataclass
class Tally:
    verdicts: dict[str, str] = field(default_factory=dict)
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0

    def add(self, question_id: str, outcome: Outcome) -> None:
        self.verdicts[question_id] = outcome.verdict
        self.input_tokens += sum(r.input_tokens for r in outcome.replies)
        self.output_tokens += sum(r.output_tokens for r in outcome.replies)
        self.calls += len(outcome.replies)

    def count(self, verdict: str) -> int:
        return sum(v == verdict for v in self.verdicts.values())

    @property
    def cost_per_1000(self) -> float:
        n = len(self.verdicts)
        per_question = (self.input_tokens * INPUT_PRICE + self.output_tokens * OUTPUT_PRICE) / 1e6 / n
        return per_question * 1000


Design = Callable[[Model, dict], Outcome]


def single(build: Callable[[str], tuple[str, str]]) -> Design:
    """A design that makes one call with the context `build(question)` returns."""

    def run(model: Model, item: dict) -> Outcome:
        system, prompt = build(item["question"])
        reply = model.complete(prompt, system=system)
        return Outcome(grade(item, reply), [reply])

    return run


def with_fallback(first: Design, second: Design) -> Design:
    """Try `first`; if the model says the answer is not in the context, run `second`."""

    def run(model: Model, item: dict) -> Outcome:
        outcome = first(model, item)
        if outcome.verdict != "abstained":
            return outcome
        retry = second(model, item)
        return Outcome(retry.verdict, outcome.replies + retry.replies)

    return run


def designs(contract: str, clauses: list[Clause]) -> dict[str, Design]:
    whole_quoted = single(lambda q: documents_first(contract, q, quote_first=True))
    select3 = single(lambda q: selected(clauses, q, k=3))
    return {
        "A whole, question first": single(lambda q: question_first(contract, q)),
        "B whole, question last": single(lambda q: documents_first(contract, q)),
        "C whole, quote first": whole_quoted,
        "D selected (3), quote first": select3,
        "E selected, fall back to C": with_fallback(select3, whole_quoted),
    }


def evaluate(design: Design, questions: list[dict]) -> Tally:
    model, tally = reader_model(), Tally()
    for item in questions:
        tally.add(item["id"], design(model, item))
    return tally


def main() -> None:
    questions = load_questions()
    print(f"{'design':<30}{'correct':>8}{'wrong':>7}{'abstain':>9}{'calls':>7}{'in tok/q':>10}{'out tok/q':>11}{'$/1,000 q':>11}")
    results = {}
    for name, design in designs(load_text(), load_clauses()).items():
        t = results[name] = evaluate(design, questions)
        n = len(questions)
        print(
            f"{name:<30}{t.count('correct'):>5}/{n}{t.count('wrong'):>7}{t.count('abstained'):>9}{t.calls:>7}"
            f"{t.input_tokens // n:>10,}{t.output_tokens // n:>11,}{t.cost_per_1000:>11.2f}"
        )
    print()
    for name, t in results.items():
        missed = [f"{q} {v}" for q, v in t.verdicts.items() if v != "correct"]
        print(f"{name[0]}: {', '.join(missed) or 'all correct'}")


if __name__ == "__main__":
    main()
