"""The bootstrap: a confidence interval for any metric.

Run with `python -m ch15.bootstrap_demo`.
"""

from collections import defaultdict
from statistics import mean

from .kvartal import PROMPT_V1, load, run_prompt
from .stats import bootstrap_ci, wilson_ci


def macro_average(rows: list[tuple[str, float]]) -> float:
    """Mean of the per-slice pass rates: every slice counts equally, whatever its size."""
    by_slice = defaultdict(list)
    for tag, value in rows:
        by_slice[tag].append(value)
    return mean(mean(values) for values in by_slice.values())


if __name__ == "__main__":
    cases, _ = load()
    run = run_prompt("prompt v1", PROMPT_V1, cases)
    scores = [r.score("correct").value for r in run.results]

    passes, n = int(sum(scores)), len(scores)
    lo, hi = bootstrap_ci(scores)
    wlo, whi = wilson_ci(passes, n)
    print(f"Pass rate {passes}/{n} = {passes / n:.1%}")
    print(f"  bootstrap 95% interval: {lo:.1%} to {hi:.1%}")
    print(f"  Wilson 95% interval:    {wlo:.1%} to {whi:.1%}")

    rows = [(r.case.tags[0], r.score("correct").value) for r in run.results]
    lo, hi = bootstrap_ci(rows, macro_average)
    print(f"\nMacro-average over 4 slices: {macro_average(rows):.1%}")
    print(f"  bootstrap 95% interval: {lo:.1%} to {hi:.1%}")
