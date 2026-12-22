"""Variance from the model itself: several trials per case.

Run with `python -m ch15.trials`.
"""

import math
from statistics import mean, pvariance

from .kvartal import PROMPT_V1, load, run_prompt

TRIALS = 5


def variance_components(per_case: list[list[float]]) -> tuple[float, float]:
    """(between-case variance, within-case variance) from a cases x trials table of scores."""
    k = len(per_case[0])
    within = mean(pvariance(row) * k / (k - 1) for row in per_case)   # trial-to-trial, per case
    between = max(0.0, pvariance([mean(row) for row in per_case]) - within / k)  # case-to-case
    return between, within


if __name__ == "__main__":
    cases, _ = load()
    # noise_seed switches on the scripted model's run-to-run variation.
    runs = [run_prompt(f"trial {t}", PROMPT_V1, cases, noise_seed=100 + t) for t in range(TRIALS)]
    per_case = [[run.results[i].score("correct").value for run in runs] for i in range(len(cases))]
    n = len(cases)

    print("Same prompt, same cases, five trials:")
    print("  pass rate per trial: " + "  ".join(f"{run.mean('correct'):.1%}" for run in runs))
    always = sum(all(row) for row in per_case)
    never = sum(not any(row) for row in per_case)
    print(f"  cases: {always} always pass, {never} always fail, {n - always - never} pass in some trials only")

    between, within = variance_components(per_case)
    print(f"\n  between-case variance {between:.4f}   within-case (trial-to-trial) variance {within:.4f}")
    print(f"  run-to-run noise of a single trial's pass rate: ±{1.96 * math.sqrt(within / n) * 100:.1f} points")

    for k in (1, 5):
        se = math.sqrt(between / n + within / (n * k))
        print(f"  standard error of the pass rate with {k} trial(s) per case: {se * 100:.1f} points")
    overall = mean(mean(row) for row in per_case)
    se = math.sqrt(pvariance([mean(row) for row in per_case]) / (n - 1))
    print(f"\n  Report: {overall:.1%} ± {1.96 * se * 100:.1f} points (95% CI), {n} cases x {TRIALS} trials")
