"""Which tier should do each job? Run both, and a cascade, on the labelled sets."""

from __future__ import annotations

from .accounting import Ledger
from .contract import Contract
from .evaluate import HEADER, field_accuracy, run_questions
from .qa import Answer, ask
from .scripted import scripted
from .simulated import LARGE, SMALL, SimClock, SimModel, Tier


def tier_model(tier: Tier, clock: SimClock) -> SimModel:
    return SimModel(scripted(tier.name.removeprefix("lexa-")), tier, clock)


def cascade(small: SimModel, large: SimModel):
    """Try the small model; hand over to the large one when the small one gives no answer."""

    def asker(contract: Contract, question: str, ledger: Ledger) -> Answer:
        first = ask(small, contract, question, mode="selected", ledger=ledger)
        if first.status == "answered":
            return first
        return ask(large, contract, question, mode="full", ledger=ledger)

    return asker


if __name__ == "__main__":
    print("Extraction: fields matching the labels, 2 contracts x 9 fields")
    for tier in (SMALL, LARGE):
        right, total, wrong, ledger = field_accuracy(tier_model(tier, SimClock()))
        print(f"  {tier.name:<12}{right}/{total}   {len(ledger.entries)} calls   ${ledger.usd:.4f}")
        for line in wrong:
            print(f"      {line}")

    print("\nQuestions: 25 questions, selected-clause context, widen on abstain\n" + HEADER)
    reports = {}
    for tier in (SMALL, LARGE):
        clock = SimClock()
        model = tier_model(tier, clock)
        reports[tier.name] = run_questions(lambda c, q, l, m=model: ask(m, c, q, mode="selected", ledger=l), clock)
    clock = SimClock()
    reports["cascade small->large"] = run_questions(cascade(tier_model(SMALL, clock), tier_model(LARGE, clock)), clock)
    for label, report in reports.items():
        print(report.row(label))
    for label, report in reports.items():
        print(f"\n{label}: wrong answers {report.ids('wrong answer')}, wrong abstentions {report.ids('wrong abstention')}")
