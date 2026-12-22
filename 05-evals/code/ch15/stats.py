"""The statistics an eval practitioner needs, in plain Python.

Standard library only. `scipy_check.py` repeats the calculations with
SciPy and NumPy to confirm the numbers.
"""

from __future__ import annotations

import math
import random
from statistics import NormalDist, mean
from typing import Callable, Sequence

from evalkit import RunResult

Z95 = NormalDist().inv_cdf(0.975)  # 1.96: 95% of a normal curve lies within 1.96 standard errors


# ---- one pass rate ----------------------------------------------------------

def standard_error(p: float, n: int) -> float:
    """Typical distance between a pass rate measured on n cases and the true rate."""
    return math.sqrt(p * (1 - p) / n)


def normal_ci(passes: int, n: int, z: float = Z95) -> tuple[float, float]:
    """The textbook interval: estimate plus or minus z standard errors."""
    p = passes / n
    margin = z * standard_error(p, n)
    return p - margin, p + margin


def wilson_ci(passes: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson interval: behaves sensibly for small n and for rates near 0 or 1."""
    p = passes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - margin, centre + margin


# ---- the bootstrap ------------------------------------------------------------

def bootstrap_ci(
    items: Sequence,
    metric: Callable[[Sequence], float] = mean,
    n_resamples: int = 10_000,
    level: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Confidence interval for any metric, by resampling the items with replacement."""
    rng = random.Random(seed)
    n = len(items)
    stats = sorted(metric([items[rng.randrange(n)] for _ in range(n)]) for _ in range(n_resamples))
    lo = stats[int((1 - level) / 2 * n_resamples)]
    hi = stats[int((1 + level) / 2 * n_resamples) - 1]
    return lo, hi


def cluster_bootstrap_ci(
    clusters: Sequence[Sequence[float]], n_resamples: int = 10_000, level: float = 0.95, seed: int = 0
) -> tuple[float, float]:
    """Interval for a mean when cases come in groups: resample whole groups, not cases."""
    def pooled_mean(sample: Sequence[Sequence[float]]) -> float:
        return sum(sum(c) for c in sample) / sum(len(c) for c in sample)

    return bootstrap_ci(clusters, pooled_mean, n_resamples, level, seed)


# ---- two systems --------------------------------------------------------------

def unpaired_diff_ci(pass_a: int, n_a: int, pass_b: int, n_b: int, z: float = Z95) -> tuple[float, float, float]:
    """Difference of two pass rates treated as independent samples: (diff, low, high)."""
    pa, pb = pass_a / n_a, pass_b / n_b
    se = math.sqrt(standard_error(pa, n_a) ** 2 + standard_error(pb, n_b) ** 2)
    return pb - pa, pb - pa - z * se, pb - pa + z * se


def paired_scores(baseline: RunResult, candidate: RunResult, scorer: str) -> list[tuple[float, float]]:
    """(baseline score, candidate score) for every case both runs contain."""
    before = {r.case.id: r.score(scorer).value for r in baseline.results}
    return [(before[r.case.id], r.score(scorer).value) for r in candidate.results if r.case.id in before]


def paired_bootstrap(
    pairs: Sequence[tuple[float, float]], n_resamples: int = 10_000, level: float = 0.95, seed: int = 0
) -> tuple[float, float, float]:
    """Mean per-case difference (candidate minus baseline) with its interval: (diff, low, high)."""
    diffs = [b - a for a, b in pairs]
    lo, hi = bootstrap_ci(diffs, mean, n_resamples, level, seed)
    return mean(diffs), lo, hi


def flip_counts(pairs: Sequence[tuple[float, float]]) -> tuple[int, int]:
    """(fixed, regressed): cases where the candidate scored higher, and lower."""
    return sum(b > a for a, b in pairs), sum(b < a for a, b in pairs)


def flip_test(fixed: int, regressed: int) -> float:
    """Exact sign test (McNemar's exact test) on the flipped cases.

    If the two systems were equally good, each flipped case would be a coin
    toss. Returns the two-sided p-value: the probability of a split at least
    this lopsided from fair coin tosses.
    """
    n, k = fixed + regressed, min(fixed, regressed)
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


# ---- how many cases -------------------------------------------------------------

def sample_size_unpaired(p1: float, p2: float, power: float = 0.80, alpha: float = 0.05) -> int:
    """Cases needed *per system* to detect p1 vs p2 when each system gets different cases."""
    z_a, z_b = NormalDist().inv_cdf(1 - alpha / 2), NormalDist().inv_cdf(power)
    variance = p1 * (1 - p1) + p2 * (1 - p2)
    return math.ceil((z_a + z_b) ** 2 * variance / (p1 - p2) ** 2)


def sample_size_paired(delta: float, flip_rate: float, power: float = 0.80, alpha: float = 0.05) -> int:
    """Cases needed when both systems run on the same cases.

    `delta` is the difference in pass rate you want to detect. `flip_rate` is
    the share of cases on which the two systems disagree.
    """
    z_a, z_b = NormalDist().inv_cdf(1 - alpha / 2), NormalDist().inv_cdf(power)
    return math.ceil((z_a + z_b) ** 2 * (flip_rate - delta ** 2) / delta ** 2)


def detectable_difference(n: int, flip_rate: float, power: float = 0.80, alpha: float = 0.05) -> float:
    """Smallest paired difference that n cases will detect with the given power."""
    z = NormalDist().inv_cdf(1 - alpha / 2) + NormalDist().inv_cdf(power)
    return z * math.sqrt(flip_rate / (n + z * z))


# ---- reporting ------------------------------------------------------------------

def report_comparison(baseline: RunResult, candidate: RunResult, scorer: str, trials: int = 1, seed: int = 0) -> str:
    """One paragraph that states a comparison the way it should be reported."""
    pairs = paired_scores(baseline, candidate, scorer)
    n = len(pairs)
    pass_a, pass_b = sum(a >= 1.0 for a, _ in pairs), sum(b >= 1.0 for _, b in pairs)
    lo_a, hi_a = wilson_ci(pass_a, n)
    lo_b, hi_b = wilson_ci(pass_b, n)
    diff, lo, hi = paired_bootstrap(pairs, seed=seed)
    fixed, regressed = flip_counts(pairs)
    p = flip_test(fixed, regressed)
    verdict = "The interval excludes zero." if lo > 0 or hi < 0 else "The interval includes zero: not distinguishable from no change."
    return (
        f"On {n} cases ({trials} trial{'s' if trials != 1 else ''} per case), {candidate.name} scored "
        f"{pass_b / n:.1%} (95% CI {lo_b:.1%} to {hi_b:.1%}) against {pass_a / n:.1%} "
        f"({lo_a:.1%} to {hi_a:.1%}) for {baseline.name}.\n"
        f"Paired difference: {diff * 100:+.1f} points (95% CI {lo * 100:+.1f} to {hi * 100:+.1f}); "
        f"{fixed} cases fixed, {regressed} regressed, sign test {'p < 0.001' if p < 0.001 else f'p = {p:.2f}'}.\n{verdict}"
    )
