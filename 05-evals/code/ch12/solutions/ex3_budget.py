"""Exercise 3: a cost and time budget for the suite, checked like any other gate.

The price is an example figure, not a real price list. Put your provider's
current prices in PRICE_PER_MILLION_TOKENS.

Run from the code/ folder:  python -m ch12.solutions.ex3_budget
"""

import shutil
import sys

from ch12.suite import HERE, run_suite

PRICE_PER_MILLION_TOKENS = 5.00  # example figure
BUDGET = {"smoke": {"dollars": 0.25, "seconds": 300}, "nightly": {"dollars": 2.00, "seconds": 1800}}


def main() -> int:
    shutil.rmtree(HERE / ".cache", ignore_errors=True)  # measure the worst case: nothing cached
    over = False
    for suite in ("smoke", "nightly"):
        _, meta = run_suite(suite, "v2")
        dollars = meta["tokens"] / 1_000_000 * PRICE_PER_MILLION_TOKENS
        ok = dollars <= BUDGET[suite]["dollars"] and meta["seconds"] <= BUDGET[suite]["seconds"]
        over = over or not ok
        print(f"{suite:<8}{meta['model_calls']:>4} calls {meta['tokens']:>7} tokens  ${dollars:.3f} "
              f"(budget ${BUDGET[suite]['dollars']:.2f})  {'ok' if ok else 'OVER BUDGET'}")
    return 1 if over else 0


if __name__ == "__main__":
    sys.exit(main())
