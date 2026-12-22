"""Try twenty prompt variants, pick the best: why the winner's score is inflated.

Run with `python -m ch15.winners`.
"""

import random
from statistics import mean

DEV, HELD_OUT, VARIANTS = 400, 2000, 20
BASELINE_RATE = 0.80


def measure(rng: random.Random, true_rate: float, n: int) -> float:
    """Pass rate observed on n cases for a system with the given true pass rate."""
    return sum(rng.random() < true_rate for _ in range(n)) / n


def one_search(rng: random.Random) -> dict:
    """Score a baseline and twenty variants on the dev set, then re-test the winner on held-out cases."""
    # Each variant is truly between 2 points worse and 2 points better than the baseline.
    true_rates = [BASELINE_RATE + rng.uniform(-0.02, 0.02) for _ in range(VARIANTS)]
    base_dev = measure(rng, BASELINE_RATE, DEV)
    dev = [measure(rng, rate, DEV) for rate in true_rates]
    best = max(range(VARIANTS), key=lambda i: dev[i])
    base_held = measure(rng, BASELINE_RATE, HELD_OUT)
    return {
        "dev": dev, "best": best, "base_dev": base_dev,
        "dev_gain": dev[best] - base_dev,
        "true_gain": true_rates[best] - BASELINE_RATE,
        "held_gain": measure(rng, true_rates[best], HELD_OUT) - base_held,
    }


if __name__ == "__main__":
    # Seed 77 gives a single search close to the 2,000-search average printed below.
    one = one_search(random.Random(77))
    print(f"One search: baseline {one['base_dev']:.1%} on a {DEV}-case dev set; twenty variants scored")
    print("  " + " ".join(f"{d * 100:.0f}" for d in sorted(one["dev"])))
    print(f"  winner on dev:        {one['dev_gain'] * 100:+.1f} points over the baseline")
    print(f"  winner on held-out:   {one['held_gain'] * 100:+.1f} points ({HELD_OUT} fresh cases)")
    print(f"  winner's true gain:   {one['true_gain'] * 100:+.1f} points (known only because this is a simulation)")

    rng = random.Random(15)
    searches = [one_search(rng) for _ in range(2000)]
    print("\nAverage over 2,000 such searches:")
    print(f"  winner's gain on dev:      {mean(s['dev_gain'] for s in searches) * 100:+.1f} points")
    print(f"  winner's gain on held-out: {mean(s['held_gain'] for s in searches) * 100:+.1f} points")
    print(f"  winner's true gain:        {mean(s['true_gain'] for s in searches) * 100:+.1f} points")

    null = [max(measure(rng, BASELINE_RATE, DEV) for _ in range(VARIANTS)) - measure(rng, BASELINE_RATE, DEV)
            for _ in range(2000)]
    print(f"\nIf all twenty variants were exactly as good as the baseline, the best would still")
    print(f"look {mean(null) * 100:+.1f} points better on average, and at least 3 points better "
          f"{mean(g >= 0.03 for g in null):.0%} of the time.")
