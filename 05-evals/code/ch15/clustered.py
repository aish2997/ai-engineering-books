"""Clustered cases: many questions about one document are not independent.

Run with `python -m ch15.clustered`.
"""

import math
import random
from statistics import mean, pvariance

from .stats import bootstrap_ci, cluster_bootstrap_ci, wilson_ci

CONTRACTS, QUESTIONS = 30, 8


def lexa_results(seed: int = 15) -> list[list[float]]:
    """Scores for 8 questions on each of 30 contracts. Some contracts are hard for every question."""
    rng = random.Random(seed)
    results = []
    for _ in range(CONTRACTS):
        # A badly scanned or unusually drafted contract drags all its questions down.
        contract_rate = rng.choice([0.95, 0.95, 0.9, 0.9, 0.85, 0.5, 0.3])
        results.append([float(rng.random() < contract_rate) for _ in range(QUESTIONS)])
    return results


if __name__ == "__main__":
    clusters = lexa_results()
    flat = [score for contract in clusters for score in contract]
    n, passes = len(flat), int(sum(flat))
    print(f"Lexa: {passes}/{n} = {passes / n:.1%} over {CONTRACTS} contracts x {QUESTIONS} questions")
    print("per-contract passes: " + " ".join(str(int(sum(c))) for c in clusters))

    lo, hi = wilson_ci(passes, n)
    print(f"\n  treating 240 questions as independent: {lo:.1%} to {hi:.1%}")
    lo, hi = bootstrap_ci(flat)
    print(f"  bootstrap over questions:              {lo:.1%} to {hi:.1%}")
    lo, hi = cluster_bootstrap_ci(clusters)
    print(f"  bootstrap over contracts:              {lo:.1%} to {hi:.1%}")

    naive_var = pvariance(flat) / n
    cluster_var = pvariance([mean(c) for c in clusters]) / CONTRACTS
    design_effect = cluster_var / naive_var
    print(f"\n  design effect {design_effect:.1f}: these {n} questions carry the information of about "
          f"{n / design_effect:.0f} independent ones")
    print(f"  standard error: {math.sqrt(naive_var) * 100:.1f} points naive, {math.sqrt(cluster_var) * 100:.1f} points clustered")
