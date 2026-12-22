"""Run each tier on the whole test set. `python -m ch09.compare` from code/."""

from __future__ import annotations

from ch09.report import HEADER, Score, row, score
from ch09.tiers import Tier, classify, large, load_tickets, medium, small


def run_tier(tier: Tier) -> Score:
    tickets = load_tickets()
    return score(tier.name, tickets, [classify(tier, t) for t in tickets])


def main() -> None:
    tickets = load_tickets()
    hard = sum(t.hard for t in tickets)
    print(f"{len(tickets)} tickets: {len(tickets) - hard} routine, {hard} hard\n")
    print(HEADER)
    scores = [run_tier(t) for t in (large(), medium(), medium("high"), small())]
    for s in scores:
        print(row(s))
    print()
    for s in scores:
        print(f"{s.name} wrong on: {', '.join(s.wrong_ids)}")


if __name__ == "__main__":
    main()
