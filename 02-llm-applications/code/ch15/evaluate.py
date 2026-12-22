"""Score extraction and question answering against the small labelled sets in data/."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Callable

from common import Model

from .accounting import Ledger
from .contract import Contract, load_all
from .extract import extract_terms
from .qa import Answer
from .schema import FIELDS, display
from .simulated import SimClock

DATA = Path(__file__).parent / "data"
Asker = Callable[[Contract, str, Ledger], Answer]


def load_questions() -> list[dict]:
    return [json.loads(line) for line in (DATA / "questions.jsonl").read_text().splitlines()]


def grade(case: dict, answer: Answer) -> str:
    """'correct', 'wrong answer' (the worst outcome) or 'wrong abstention'."""
    if not case["answerable"]:
        return "correct" if answer.status == "abstained" else "wrong answer"
    if answer.status == "abstained":
        return "wrong abstention"
    cited = {c.clause for c in answer.citations}
    says_it = all(s.casefold() in answer.text.casefold() for s in case["must_contain"])
    return "correct" if says_it and set(case["clauses"]) <= cited else "wrong answer"


@dataclass
class Report:
    grades: dict[str, str] = field(default_factory=dict)  # question id -> grade
    calls: int = 0
    input_tokens: int = 0
    cached_tokens: int = 0
    usd: float = 0.0
    seconds: list[float] = field(default_factory=list)

    def count(self, grade_name: str) -> int:
        return sum(1 for g in self.grades.values() if g == grade_name)

    def ids(self, grade_name: str) -> list[str]:
        return [i for i, g in self.grades.items() if g == grade_name]

    def row(self, label: str) -> str:
        n = len(self.grades)
        return (f"{label:<26}{self.count('correct'):>3}/{n}{self.count('wrong answer'):>8}{self.count('wrong abstention'):>12}"
                f"{self.calls:>7}{self.usd / n * 1000:>10.2f}{median(self.seconds):>8.1f}s")


HEADER = f"{'':<25}{'correct':>7}{'wrong':>8}{'wrong':>12}{'model':>7}{'$ per':>10}{'median':>9}\n" \
         f"{'':<25}{'':>7}{'answer':>8}{'abstention':>12}{'calls':>7}{'1,000 q':>10}{'latency':>9}"


def run_questions(asker: Asker, clock: SimClock) -> Report:
    contracts, report = load_all(), Report()
    for case in load_questions():
        ledger, started = Ledger(), clock.now()
        answer = asker(contracts[case["contract"]], case["question"], ledger)
        report.grades[case["id"]] = grade(case, answer)
        report.calls += len(ledger.entries)
        report.input_tokens += sum(e.input_tokens for e in ledger.entries)
        report.cached_tokens += sum(e.cached_tokens for e in ledger.entries)
        report.usd += ledger.usd
        report.seconds.append(clock.now() - started)
        clock.sleep(30)  # the next question arrives half a minute later
    return report


def field_accuracy(model: Model) -> tuple[int, int, list[str], Ledger]:
    """Fields that match the lawyer-checked labels, over both contracts."""
    gold = json.loads((DATA / "terms_gold.json").read_text())
    ledger, right, wrong = Ledger(), 0, []
    for contract in load_all().values():
        terms = extract_terms(model, contract, ledger).terms
        for name in FIELDS:
            got, want = display(getattr(terms, name).value), gold[contract.id][name]
            # Free-text fields are compared loosely; everything else must match exactly.
            ok = want.casefold() in got.casefold() if name in ("governing_law", "liability_cap") and want != "not stated" else got == want
            right += ok
            if not ok:
                wrong.append(f"{contract.id}.{name}: got {got!r}, expected {want!r}")
    return right, 2 * len(FIELDS), wrong, ledger
