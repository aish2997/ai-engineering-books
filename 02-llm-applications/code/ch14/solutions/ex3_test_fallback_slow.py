"""Exercise 3: failure tests for a case the chapter's tests do not cover: a slow fallback.

Run from code/:  python -m pytest ch14/solutions/ex3_test_fallback_slow.py -q
"""
from __future__ import annotations

from ch14.clock import SimClock
from ch14.faulty import FaultyModel
from ch14.helpline import ResilientHelpline, scripted_helpline


def service(clock: SimClock, primary_faults: list, fallback_faults: list) -> ResilientHelpline:
    primary = FaultyModel(scripted_helpline("primary"), clock, "primary", faults=primary_faults)
    fallback = FaultyModel(scripted_helpline("fallback"), clock, "fallback", faults=fallback_faults)
    return ResilientHelpline(primary, clock, fallback=fallback)


def test_slow_fallback_is_also_cut_off():
    clock = SimClock()
    outcome = service(clock, ["overloaded", "overloaded"], ["slow"]).answer("How much is express shipping?")
    assert outcome.source == "faq"
    assert clock.now < 30  # two quick failures, one backoff, one 10-second timeout: still inside a user's patience


def test_worst_case_wait_is_bounded():
    clock = SimClock()
    service(clock, ["hang", "hang"], ["hang"]).answer("Where is my parcel?")
    assert clock.now <= 10 + 0.5 + 10 + 10  # two timeouts, the longest first backoff, the fallback's timeout
