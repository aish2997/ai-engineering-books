"""Step 9: the release report. Reads the held-out split, which nothing else touches."""

from __future__ import annotations

import math
import random

from .gates import check_gates
from .judge import RUBRIC_V2, agreement, load_labels
from .suite import KINDS, case_passes, evaluate, pass_rate


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a pass rate. Unlike a bootstrap, it stays sensible at 0/n and n/n."""
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def sign_test(fixed: int, broken: int) -> float:
    """Two-sided exact test on the cases that changed: is a split this uneven luck?"""
    n, k = fixed + broken, min(fixed, broken)
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def bootstrap_diff(diffs: list[int], rounds: int = 10_000, seed: int = 16) -> tuple[float, float]:
    """95% interval for the mean per-case difference, resampling cases (Chapter 15)."""
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(rounds))
    return means[int(0.025 * rounds)], means[int(0.975 * rounds) - 1]


def main(baseline: str = "v1", candidate: str = "v4", replaces: str = "v3") -> bool:
    base, cand = evaluate(baseline, "heldout"), evaluate(candidate, "heldout")
    n = len(cand.results)
    print(f"RELEASE REPORT: lexa-{candidate} against lexa-{baseline} (the pilot build), {n} held-out cases")
    print(f"  {'version':<8} {'passing':>8} {'95% interval':>16}   " + "  ".join(f"{k:>13}" for k in KINDS))
    for run, name in ((base, baseline), (cand, candidate)):
        k, _ = pass_rate(run)
        lo, hi = wilson(k, n)
        slices = "  ".join(f"{'%d/%d' % pass_rate(run, kind):>13}" for kind in KINDS)
        print(f"  {name:<8} {k:>5}/{n} {f'{lo:.2f} to {hi:.2f}':>16}   {slices}")

    before = {r.case.id: case_passes(r) for r in base.results}
    diffs = [int(case_passes(r)) - int(before[r.case.id]) for r in cand.results]
    fixed, broken = diffs.count(1), diffs.count(-1)
    lo, hi = bootstrap_diff(diffs)
    p = sign_test(fixed, broken)
    print(f"  paired, same {n} cases: fixed {fixed}, broken {broken}, unchanged {diffs.count(0)}")
    print(f"  difference in pass rate: {sum(diffs) / n:+.2f} (95% interval {lo:+.2f} to {hi:+.2f}), sign test p = {p:.4f}")

    failures = [r for r in cand.results if not case_passes(r)]
    print(f"  held-out failures in {candidate}: {len(failures)}")
    for r in failures:
        why = "; ".join(f"{s.name}: {s.reason}" for s in r.scores if not s.passed)
        print(f"    {r.case.id} [{r.case.tags[0]}] {why}")

    kappa = agreement(RUBRIC_V2, [row for row in load_labels() if row["part"] == "check"])["kappa"]
    gate_ok = all(ok for _, _, ok in check_gates(evaluate(candidate), evaluate(replaces)))
    unanswerable_ok = pass_rate(cand, "unanswerable")[0] == pass_rate(cand, "unanswerable")[1]
    criteria = [
        ("regression gate passes on the dev split", gate_ok),
        (f"judge kappa on its check half >= 0.80 (is {kappa:.2f})", kappa >= 0.80),
        ("no held-out case broken against the pilot build", broken == 0),
        ("improvement interval excludes zero", lo > 0),
        ("no invented answer on held-out unanswerable questions", unanswerable_ok),
    ]
    print("  release criteria:")
    for text, ok in criteria:
        print(f"    [{'x' if ok else ' '}] {text}")
    ship = all(ok for _, ok in criteria)
    known = f" with {len(failures)} known issue{'s' if len(failures) > 1 else ''} logged" if ship and failures else ""
    print(f"  DECISION: {'SHIP lexa-' + candidate + known if ship else 'HOLD lexa-' + candidate}")
    return ship


if __name__ == "__main__":
    main()
