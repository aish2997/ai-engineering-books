"""Why checking an A/B test every day and stopping at the first "win" misleads.

Simulates 2,000 experiments in which both variants are the SAME system, so
every declared winner is a false alarm.

Run from the code/ folder:  python -m ch13.peeking
"""

from __future__ import annotations

import math
import random

EXPERIMENTS = 2000
DAYS = 14
PER_DAY = 300  # questions per variant per day
TRUE_RATE = 0.82  # identical for both variants


def looks_significant(wins_a: int, wins_b: int, n: int) -> bool:
    """The usual test: is the gap more than about twice its own noise? (Chapter 15.)"""
    pooled = (wins_a + wins_b) / (2 * n)
    noise = math.sqrt(2 * pooled * (1 - pooled) / n)
    return abs(wins_a - wins_b) / n > 1.96 * noise


def main() -> None:
    rng = random.Random(42)
    stopped_early = at_end = 0
    for _ in range(EXPERIMENTS):
        a = b = 0
        peeked = False
        for day in range(1, DAYS + 1):
            a += sum(rng.random() < TRUE_RATE for _ in range(PER_DAY))
            b += sum(rng.random() < TRUE_RATE for _ in range(PER_DAY))
            if looks_significant(a, b, day * PER_DAY):
                peeked = True
        stopped_early += peeked
        at_end += looks_significant(a, b, DAYS * PER_DAY)
    print(f"{EXPERIMENTS} experiments with no real difference, {DAYS} days each")
    print(f"declared a winner when checked once, at the end:      {at_end / EXPERIMENTS:.1%}")
    print(f"declared a winner on some day when checked every day: {stopped_early / EXPERIMENTS:.1%}")


if __name__ == "__main__":
    main()
