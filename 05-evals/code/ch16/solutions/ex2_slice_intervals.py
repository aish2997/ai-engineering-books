"""Exercise 2: how much does a perfect score on a small slice actually prove?

    python -m ch16.solutions.ex2_slice_intervals
"""

from ..report import wilson
from ..suite import KINDS, evaluate, pass_rate

if __name__ == "__main__":
    run = evaluate("v4")
    print("lexa-v4 on the dev split: pass rate per slice with a 95% Wilson interval")
    for kind in KINDS:
        k, n = pass_rate(run, kind)
        lo, hi = wilson(k, n)
        print(f"  {kind:<14} {k:>2}/{n:<2}  {lo:.2f} to {hi:.2f}")
    for target in (0.80, 0.90, 0.95):
        n = next(n for n in range(1, 500) if wilson(n, n)[0] >= target)
        print(f"  a perfect score needs {n} cases before its lower bound reaches {target:.2f}")
