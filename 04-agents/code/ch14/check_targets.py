"""Turn the targets into a check that passes or fails.

Run from the code/ folder:  python -m ch14.check_targets
It exits with status 1 if the configuration you intend to ship misses a target.
"""

import sys

from .harness import BASELINE, FINAL, REJECTED, ROUTED_V1, Summary, run_mix, summarise

TARGETS = {
    "resolution rate": (lambda s: s.resolved / s.tickets, ">=", 1.00),  # no worse than the baseline's 40/40
    "p95 latency (s)": (lambda s: s.p95, "<=", 15.0),
    "p50 time to first text (s)": (lambda s: s.first_text_p50, "<=", 2.0),
    "cost per resolved ticket ($)": (lambda s: s.cost_per_resolved, "<=", 0.01),
}


def check(summary: Summary) -> bool:
    ok = True
    print(summary.name)
    for name, (measure, op, limit) in TARGETS.items():
        value = measure(summary)
        passed = value >= limit if op == ">=" else value <= limit
        ok &= passed
        print(f"  {'PASS' if passed else 'FAIL'}  {name:<30}{value:>8.4f}  (target {op} {limit})")
    return ok


def main() -> None:
    for cfg in [BASELINE, ROUTED_V1, *REJECTED]:
        check(summarise(cfg, run_mix(cfg)))
    shipping = check(summarise(FINAL, run_mix(FINAL)))
    print("\nship" if shipping else "\ndo not ship")
    sys.exit(0 if shipping else 1)


if __name__ == "__main__":
    main()
