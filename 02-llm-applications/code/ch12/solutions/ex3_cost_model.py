"""Exercise 3: when does the classifier pay for itself?

python -m ch12.solutions.ex3_cost_model

All prices are illustrative. Change the constants to your own figures.
"""

from __future__ import annotations

COST_PER_CALL = 0.000260  # dollars; from `python -m ch12.compare`, small-model price
ESCALATION_RATE = 0.32  # share of tickets the hybrid still sends to the model
LABELS = 1000
COST_PER_LABEL = 0.15  # dollars for a support agent to label one ticket
ENGINEER_DAYS = 4  # build, measure, deploy and monitor the classifier
ENGINEER_DAY_COST = 600.0


def daily_saving(tickets_per_day: int, price_multiplier: float = 1.0) -> float:
    return tickets_per_day * COST_PER_CALL * price_multiplier * (1 - ESCALATION_RATE)


def main() -> None:
    build = LABELS * COST_PER_LABEL + ENGINEER_DAYS * ENGINEER_DAY_COST
    print(f"one-off cost of the classifier: ${build:,.0f}")
    print(f"{'tickets/day':>12} {'model price':>12} {'saving/day':>11} {'payback':>12}")
    for volume in (2_000, 40_000, 400_000):
        for label, multiplier in (("small", 1.0), ("large (5x)", 5.0)):
            saving = daily_saving(volume, multiplier)
            print(f"{volume:>12,} {label:>12} {'$' + format(saving, '.2f'):>11} {build / saving:>7.0f} days")
    print("At 40,000 tickets a day and a small-model price, money alone takes about a year")
    print("to repay the work. The case for the classifier at that volume is latency and")
    print("independence from the provider. At ten times the volume, or with a large model,")
    print("cost becomes a reason too.")


if __name__ == "__main__":
    main()
