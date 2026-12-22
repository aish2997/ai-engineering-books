"""Exercise 4: with a fixed budget of model calls, more trials or more cases?

Run with `python -m ch15.solutions.ex4_trials_or_cases`.
"""

import math

from ..kvartal import PROMPT_V1, load, run_prompt
from ..trials import variance_components

if __name__ == "__main__":
    cases, _ = load()
    runs = [run_prompt(f"trial {t}", PROMPT_V1, cases, noise_seed=100 + t) for t in range(5)]
    per_case = [[run.results[i].score("correct").value for run in runs] for i in range(len(cases))]
    between, within = variance_components(per_case)
    print(f"{'cases':>6}{'trials':>8}{'model calls':>13}{'std error (points)':>20}")
    for n, k in [(150, 1), (150, 5), (150, 20), (375, 2), (750, 1)]:
        se = math.sqrt(between / n + within / (n * k))
        print(f"{n:>6}{k:>8}{n * k:>13}{se * 100:>20.1f}")
    print("Trials shrink only the within-case part. For the same 750 calls, more cases wins.")
