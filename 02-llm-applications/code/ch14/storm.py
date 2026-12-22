"""Retry storms: how layers of retries multiply load on a service that is already failing.

Run from code/:  python -m ch14.storm
"""
from __future__ import annotations

import random

from ch14.clock import SimClock
from ch14.errors import ModelError
from ch14.faulty import FaultyModel, outage
from ch14.helpline import SYSTEM, scripted_helpline
from ch14.resilient import RetryBudget, RetryPolicy, call_with_retry
from common.llm import user

REQUESTS = 100


def run(sdk_attempts: int, app_attempts: int, queue_attempts: int, budget: RetryBudget | None) -> int:
    """100 user requests during a total outage, through three layers that each retry."""
    clock = SimClock()
    model = FaultyModel(scripted_helpline(), clock, schedule=outage(0, 1e9, hang_share=0.0))
    rng = random.Random(5)
    fast = RetryPolicy(max_attempts=1)

    def sdk_call() -> None:  # layer 1: the SDK's built-in retries
        call_with_retry(lambda n: model.chat([user("hi")], system=SYSTEM, timeout=10), clock,
                        RetryPolicy(max_attempts=sdk_attempts), rng, budget)

    def app_call() -> None:  # layer 2: the retry loop somebody added in the application
        for attempt in range(app_attempts):
            try:
                return sdk_call()
            except ModelError:
                if attempt == app_attempts - 1 or (budget and not budget.allow_retry()):
                    raise

    for _ in range(REQUESTS):  # layer 3: the job queue redelivers failed jobs
        for attempt in range(queue_attempts):
            try:
                app_call()
                break
            except ModelError:
                if budget and not budget.allow_retry():
                    break
    return len(model.attempts)


def main() -> None:
    print(f"{REQUESTS} user requests while the provider is down:")
    for label, layers in [("SDK retries only (3 attempts)", (3, 1, 1)), ("+ application loop (3 attempts)", (3, 3, 1)),
                          ("+ queue redelivery (3 attempts)", (3, 3, 3))]:
        calls = run(*layers, budget=None)
        print(f"  {label:<34} {calls:>5} calls to the provider ({calls / REQUESTS:.0f}x)")
    calls = run(3, 3, 3, budget=RetryBudget(ratio=0.1, cap=10))
    print(f"  {'same three layers, shared budget':<34} {calls:>5} calls to the provider ({calls / REQUESTS:.2f}x)")


if __name__ == "__main__":
    main()
