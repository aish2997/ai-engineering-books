"""Exercise 4: a brownout. The primary is not down, it fails 40% of the time for 20 minutes.

Run from code/:  python -m ch14.solutions.ex4_brownout
A breaker that needs 5 failures in a row rarely opens here; retries carry the load,
and the retry budget decides how much extra traffic you send.
"""
from __future__ import annotations

from ch14 import replay as r
from ch14.clock import SimClock
from ch14.faulty import FaultyModel, flaky
from ch14.helpline import ResilientHelpline, scripted_helpline
from ch14.resilient import CircuitBreaker, RetryBudget

WINDOW = (600.0, 1800.0)


def build(budget_ratio: float):
    def make(clock: SimClock) -> ResilientHelpline:
        primary = FaultyModel(scripted_helpline("primary"), clock, "primary", schedule=flaky(*WINDOW, 0.4, "overloaded"), seed=1)
        fallback = FaultyModel(scripted_helpline("fallback"), clock, "fallback", latency=3.0, seed=2)
        return ResilientHelpline(primary, clock, fallback=fallback, budget=RetryBudget(ratio=budget_ratio),
                                 breaker=CircuitBreaker(clock, threshold=5, cooldown=30))
    return make


if __name__ == "__main__":
    for ratio in (0.1, 0.5):
        service, results = r.replay(build(ratio))
        during = [o for t, o in results if WINDOW[0] <= t < WINDOW[1]]
        calls = sum(WINDOW[0] <= t < WINDOW[1] for t, _ in service.primary.attempts)
        sources = {s: sum(o.source == s for o in during) for s in ("primary", "fallback", "faq", "handoff")}
        opened = sum(state == "open" for _, state in service.breaker.transitions)
        print(f"budget ratio {ratio}: {len(during)} requests, {sources}, {calls} primary calls, "
              f"retries denied {service.budget.denied}, breaker opened {opened} times")
