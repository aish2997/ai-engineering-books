"""Standard error and confidence intervals for a pass rate.

Run with `python -m ch15.intervals`.
"""

import random

from .stats import Z95, normal_ci, standard_error, wilson_ci


def simulate_runs(true_rate: float, n: int, runs: int, seed: int = 15) -> list[float]:
    """Pass rates you would measure on `runs` different random eval sets of n cases."""
    rng = random.Random(seed)
    return [sum(rng.random() < true_rate for _ in range(n)) / n for _ in range(runs)]


if __name__ == "__main__":
    print("1. A system whose true pass rate is 80%, measured on ten different 50-case sets:")
    print("   " + "  ".join(f"{r:.0%}" for r in simulate_runs(0.80, 50, 10)))

    rates = simulate_runs(0.80, 50, 10_000)
    mean = sum(rates) / len(rates)
    spread = (sum((r - mean) ** 2 for r in rates) / len(rates)) ** 0.5
    print(f"\n2. Over 10,000 such sets: standard deviation of the measured rate = {spread:.4f}")
    print(f"   formula sqrt(p(1-p)/n) = {standard_error(0.80, 50):.4f}")

    print("\n3. 95% margin of error for a measured pass rate of 80%")
    print(f"   {'n':>6}{'std error':>11}{'margin':>9}{'normal interval':>20}{'Wilson interval':>20}")
    for n in (50, 100, 200, 500, 1000, 2000):
        passes = round(0.8 * n)
        lo, hi = normal_ci(passes, n)
        wlo, whi = wilson_ci(passes, n)
        se = standard_error(0.8, n)
        print(f"   {n:>6}{se:>11.3f}{'±' + format(Z95 * se * 100, '.1f'):>9}"
              f"{f'{lo:.1%} to {hi:.1%}':>20}{f'{wlo:.1%} to {whi:.1%}':>20}")

    print("\n4. Small slices: where the normal interval breaks")
    for passes, n in [(8, 8), (7, 8), (11, 12), (18, 20), (2, 20)]:
        lo, hi = normal_ci(passes, n)
        wlo, whi = wilson_ci(passes, n)
        print(f"   {passes:>2}/{n:<3} normal {lo:>7.1%} to {hi:>6.1%}    Wilson {wlo:>6.1%} to {whi:>6.1%}")
