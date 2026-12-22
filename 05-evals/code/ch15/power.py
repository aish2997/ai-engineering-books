"""How many cases do you need to detect a given difference?

Run with `python -m ch15.power`.
"""

import random

from .stats import flip_test, sample_size_paired, sample_size_unpaired


def simulated_power(n: int, p_fix: float, p_regress: float, runs: int = 2000, seed: int = 15) -> float:
    """Share of simulated paired experiments in which the sign test reaches p < 0.05."""
    rng = random.Random(seed)
    hits = 0
    for _ in range(runs):
        fixed = regressed = 0
        for _ in range(n):
            u = rng.random()
            fixed += u < p_fix
            regressed += p_fix <= u < p_fix + p_regress
        hits += fixed > regressed and flip_test(fixed, regressed) < 0.05
    return hits / runs


if __name__ == "__main__":
    print("Cases needed for an 80% chance of detecting a difference (5% significance level)")
    print("Baseline pass rate 80%. Paired columns: both systems run on the same cases.\n")
    print(f"{'difference':>10}{'unpaired, per system':>22}{'paired, 10% flips':>19}{'paired, 20% flips':>19}")
    for points in (1, 2, 3, 5, 10):
        d = points / 100
        paired = [sample_size_paired(d, f) if f >= d else None for f in (0.10, 0.20)]
        print(f"{points:>8} pt{sample_size_unpaired(0.80, 0.80 + d):>22,}"
              + "".join(f"{n:>19,}" if n else f"{'-':>19}" for n in paired))

    n = sample_size_paired(0.03, 0.113)
    print(f"\nCheck by simulation: {n} paired cases, 7.2% of cases fixed and 4.2% regressed (a true +3 points)")
    print(f"  sign test reaches p < 0.05 in {simulated_power(n, 0.0717, 0.0417):.0%} of 2,000 simulated experiments")
    print(f"  with 150 cases: {simulated_power(150, 0.0717, 0.0417):.0%}")
