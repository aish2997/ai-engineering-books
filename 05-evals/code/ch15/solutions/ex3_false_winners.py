"""Exercise 3: twenty variants that are all exactly as good as the baseline.

How often does at least one "win" at p < 0.05, and at the corrected p < 0.05/20?
Run with `python -m ch15.solutions.ex3_false_winners`.
"""

import random

from ..stats import flip_test

N, VARIANTS, SEARCHES = 400, 20, 1000


def best_p_value(rng: random.Random) -> float:
    """Smallest sign-test p-value among twenty null variants, each flipping 5% + 5% of cases."""
    p_values = []
    for _ in range(VARIANTS):
        fixed = sum(rng.random() < 0.05 for _ in range(N))
        regressed = sum(rng.random() < 0.05 for _ in range(N))
        p_values.append(flip_test(fixed, regressed) if fixed > regressed else 1.0)
    return min(p_values)


if __name__ == "__main__":
    rng = random.Random(15)
    best = [best_p_value(rng) for _ in range(SEARCHES)]
    print(f"{SEARCHES} searches over {VARIANTS} variants with no real difference:")
    print(f"  some variant 'wins' at p < 0.05:      {sum(p < 0.05 for p in best) / SEARCHES:.0%} of searches")
    print(f"  some variant 'wins' at p < 0.05 / 20: {sum(p < 0.05 / VARIANTS for p in best) / SEARCHES:.1%} of searches")
