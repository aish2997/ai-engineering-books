"""Why backoff needs jitter: 200 clients that all failed at the same instant.

Run from code/:  python -m ch14.backoff_demo
"""
from __future__ import annotations

import random
from collections import Counter

from ch14.resilient import RetryPolicy, backoff_delay

CLIENTS, RETRIES = 200, 4


def retry_times(policy: RetryPolicy, rng: random.Random) -> list[float]:
    """When one client sends each retry, if every attempt keeps failing."""
    now, times = 0.0, []
    for n in range(1, RETRIES + 1):
        now += backoff_delay(n, policy, rng)
        times.append(now)
    return times


def main() -> None:
    rng = random.Random(42)
    for label, policy in [("no jitter", RetryPolicy(base=1.0, cap=8.0, jitter=False)), ("full jitter", RetryPolicy(base=1.0, cap=8.0))]:
        one = retry_times(policy, random.Random(3))
        per_slot = Counter(int(t * 10) for _ in range(CLIENTS) for t in retry_times(policy, rng))
        print(f"{label}: one client retries at " + ", ".join(f"{t:.1f}s" for t in one))
        print(f"  busiest tenth of a second: {max(per_slot.values())} of {CLIENTS * RETRIES} retries arrive together")


if __name__ == "__main__":
    main()
