"""Exercise 4: replay the outage with the circuit breaker off, on, and on with a shorter timeout.

Run from code/:  python -m ch15.solutions.ex4_breaker_and_timeout
"""

from __future__ import annotations

from ch15.lexa import build
from ch15.reliability import RetryPolicy, Unavailable

OUTAGE = (100.0, 400.0)
QUESTIONS = ["How long is the initial term?", "Which law governs the agreement?", "Can the price go up?"]


def replay(policy: RetryPolicy, timeout: float) -> list[float]:
    """Seconds each of the 15 users who arrive during the outage waits."""
    lexa, primary, _ = build(policy)
    primary.outage, primary.timeout = OUTAGE, timeout
    waits = []
    for i in range(30):
        lexa.clock.t = arrival = i * 20.0
        try:
            lexa.ask("msa-harbourline", QUESTIONS[i % 3])
        except Unavailable:
            pass
        if OUTAGE[0] <= arrival < OUTAGE[1]:
            waits.append(lexa.clock.now() - arrival)
    return waits


if __name__ == "__main__":
    for label, policy, timeout in [
        ("no breaker, 15s timeout", RetryPolicy(breaker_after=10**9), 15.0),
        ("breaker, 15s timeout", RetryPolicy(), 15.0),
        ("breaker, 6s timeout", RetryPolicy(), 6.0),
    ]:
        waits = sorted(replay(policy, timeout))
        print(f"{label:<26}median wait {waits[len(waits) // 2]:>5.1f}s   longest {waits[-1]:>5.1f}s   "
              f"users waiting over 5s: {sum(w > 5 for w in waits)}/15   total waiting {sum(waits):>6.1f}s")
