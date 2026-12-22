"""Exercise 1: a deadline for the whole request, not only per attempt.

Run from code/:  python -m ch14.solutions.ex1_deadline
"""
from __future__ import annotations

import random
from typing import Callable

from ch14.clock import SimClock
from ch14.errors import ModelError, ModelTimeout
from ch14.faulty import FaultyModel
from ch14.helpline import scripted_helpline
from ch14.resilient import RetryPolicy, backoff_delay, check_reply
from common.llm import Reply, user


def call_with_deadline(call: Callable[[float], Reply], clock: SimClock, policy: RetryPolicy, rng: random.Random, deadline: float) -> Reply:
    """`call(timeout)` gets whatever time is left, so no attempt can run past the deadline."""
    give_up_at = clock.now + deadline
    for attempt in range(1, policy.max_attempts + 1):
        remaining = give_up_at - clock.now
        if remaining <= 0:
            raise ModelTimeout(f"deadline of {deadline:.0f}s passed before attempt {attempt}")
        try:
            return check_reply(call(remaining))
        except ModelError as error:
            if not error.retryable or attempt == policy.max_attempts:
                raise
            clock.sleep(min(backoff_delay(attempt, policy, rng), max(0.0, give_up_at - clock.now)))
    raise AssertionError("unreachable")


if __name__ == "__main__":
    for faults in (["hang", None], ["hang", "hang", "hang", "hang"]):
        clock = SimClock()
        model = FaultyModel(scripted_helpline(), clock, faults=list(faults))
        try:
            reply = call_with_deadline(
                lambda remaining: model.chat([user("How long does a refund take?")], timeout=min(8.0, remaining)),
                clock, RetryPolicy(max_attempts=4), random.Random(1), deadline=15.0,
            )
            print(f"{faults}: answered after {clock.now:.1f}s in {len(model.attempts)} attempts")
        except ModelError as error:
            print(f"{faults}: gave up after {clock.now:.1f}s in {len(model.attempts)} attempts ({error})")
