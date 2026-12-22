"""Exercise 1: margins at other pass rates, and the n needed for a target margin.

Run with `python -m ch15.solutions.ex1_margins`.
"""

import math

from ..stats import Z95, standard_error


def cases_for_margin(p: float, margin: float) -> int:
    """Smallest n whose 95% margin of error is at most `margin` for a pass rate near p."""
    return math.ceil(Z95 ** 2 * p * (1 - p) / margin ** 2)


if __name__ == "__main__":
    print(f"{'n':>6}" + "".join(f"{f'rate {p:.0%}':>12}" for p in (0.5, 0.8, 0.95)))
    for n in (50, 100, 200, 500, 1000):
        print(f"{n:>6}" + "".join(f"{'±' + format(Z95 * standard_error(p, n) * 100, '.1f'):>12}" for p in (0.5, 0.8, 0.95)))
    print("\nCases needed for a margin of ±2 points:")
    for p in (0.5, 0.8, 0.95):
        print(f"  rate {p:.0%}: {cases_for_margin(p, 0.02):,}")
