"""Exercise 2: report prompt v3 against prompt v2 on all 250 cases.

Run with `python -m ch15.solutions.ex2_v3_vs_v2`.
"""

from ..kvartal import PROMPT_V2, PROMPT_V3, load, run_prompt
from ..stats import report_comparison

if __name__ == "__main__":
    cases, extra = load()
    everything = cases + extra
    print(report_comparison(run_prompt("prompt v2", PROMPT_V2, everything),
                            run_prompt("prompt v3", PROMPT_V3, everything), "correct"))
