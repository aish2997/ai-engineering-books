"""Replay the 40-minute outage against the old design and the new ones.

Run from code/:  python -m ch14.replay

One hour of traffic, a question every 15 seconds. The primary model is down
from minute 10 to minute 50: half of the calls hang, half return 'overloaded'.
The fallback model is healthy but rate-limits 30% of calls from minute 20 to
minute 35, when everybody else is failing over to it too.

Requests are replayed one at a time in arrival order, each starting the clock
at its own arrival time. Overlapping requests therefore do not interleave;
that is accurate enough to compare designs, and it is not a load test.
"""
from __future__ import annotations

from typing import Callable

from ch14.clock import SimClock, mmss
from ch14.faulty import FaultyModel, flaky, outage
from ch14.helpline import QUESTIONS, NaiveHelpline, Outcome, ResilientHelpline, scripted_helpline
from ch14.resilient import CircuitBreaker, RetryBudget, RetryPolicy

OUTAGE = (600.0, 3000.0)
EVERY, TOTAL = 15.0, 3600.0
PATIENCE = 30.0  # a chat user who has waited this long has left


def primary_model(clock: SimClock) -> FaultyModel:
    return FaultyModel(scripted_helpline("primary"), clock, "primary", latency=2.0, schedule=outage(*OUTAGE, background=0.02), seed=1)


def fallback_model(clock: SimClock) -> FaultyModel:
    return FaultyModel(scripted_helpline("fallback"), clock, "fallback", latency=3.0, schedule=flaky(1200, 2100, 0.3), retry_after=30, seed=2)


def naive(clock: SimClock):
    return NaiveHelpline(primary_model(clock), clock)


def retries_only(clock: SimClock):
    return ResilientHelpline(primary_model(clock), clock, degrade=False, budget=None, policy=RetryPolicy(max_attempts=5))


def full(clock: SimClock):
    return ResilientHelpline(
        primary_model(clock), clock, fallback=fallback_model(clock),
        budget=RetryBudget(ratio=0.1), breaker=CircuitBreaker(clock, threshold=5, cooldown=30.0),
    )


def replay(build: Callable[[SimClock], object]) -> tuple[object, list[tuple[float, Outcome]]]:
    clock = SimClock()
    service = build(clock)
    results = []
    arrival, i = 0.0, 0
    while arrival < TOTAL:
        clock.now = arrival
        outcome = service.answer(QUESTIONS[i % len(QUESTIONS)])
        outcome.seconds = clock.now - arrival
        results.append((arrival, outcome))
        arrival, i = arrival + EVERY, i + 1
    return service, results


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(p * len(ordered)))]


def report(name: str, service, results: list[tuple[float, Outcome]]) -> None:
    during = [o for t, o in results if OUTAGE[0] <= t < OUTAGE[1]]
    count = lambda source: sum(o.source == source for o in during)
    waits = [o.seconds for o in during]
    in_time = sum(o.source != "error" and o.seconds <= PATIENCE for o in during)
    calls = sum(OUTAGE[0] <= t < OUTAGE[1] for t, _ in service.primary.attempts)
    print(f"{name}")
    print(f"  requests during the outage: {len(during)}   useful reply within {PATIENCE:.0f}s: {in_time}")
    print(f"  by source: primary {count('primary')}, fallback {count('fallback')}, policy answer {count('faq')}, "
          f"hand-off {count('handoff')}, error {count('error')}")
    print(f"  wait: median {percentile(waits, 0.5):.1f}s, p95 {percentile(waits, 0.95):.1f}s, longest {max(waits):.1f}s")
    print(f"  calls sent to the failing primary during the outage: {calls}")
    after = [o for t, o in results if t >= OUTAGE[1]]
    print(f"  after the outage: {sum(o.source == 'primary' for o in after)} of {len(after)} answered by the primary\n")


def main() -> None:
    for name, build in [("BEFORE: SDK defaults", naive), ("RETRIES ONLY: 10s timeout, 5 attempts with backoff", retries_only),
                        ("AFTER: timeout, 2 attempts, budget, breaker, fallback, degraded mode", full)]:
        service, results = replay(build)
        report(name, service, results)
    print("breaker transitions (first 6, last 2):")
    moves = service.breaker.transitions
    for t, state in moves[:6] + moves[-2:]:
        print(f"  {mmss(t)}  {state}")
    print(f"  ({len(moves)} transitions in total)\n")
    print("log for the request that arrived at 25:00:")
    request = int(1500 / EVERY) + 1
    for entry in service.log:
        if entry["request"] == request:
            print(f"  {entry}")


if __name__ == "__main__":
    main()
