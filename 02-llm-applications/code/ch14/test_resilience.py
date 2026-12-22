"""Failure tests: inject each fault and assert what the design does about it.

Run from code/:  python -m pytest ch14 -q
"""
from __future__ import annotations

import random

import pytest

from ch14.clock import SimClock
from ch14.errors import AuthenticationFailed, ModelTimeout, Overloaded, RateLimited
from ch14.faulty import FaultyModel
from ch14.helpline import HANDOFF, ResilientHelpline, scripted_helpline
from ch14.resilient import CircuitBreaker, RetryBudget, RetryPolicy, call_with_retry
from common.llm import user

ASK = [user("How long does a refund take?")]


def model(clock: SimClock, faults: list, name: str = "primary", **kwargs) -> FaultyModel:
    return FaultyModel(scripted_helpline(name), clock, name, faults=faults, **kwargs)


def retry(m: FaultyModel, clock: SimClock, **policy):
    return call_with_retry(lambda n: m.chat(ASK, timeout=10), clock, RetryPolicy(**policy), random.Random(0))


def test_hung_call_is_cut_off_at_the_timeout():
    clock = SimClock()
    with pytest.raises(ModelTimeout):
        model(clock, ["hang"]).chat(ASK, timeout=10)
    assert clock.now == 10


def test_transient_error_is_retried_and_succeeds():
    clock = SimClock()
    m = model(clock, ["overloaded", None])
    assert "5 business days" in retry(m, clock).text
    assert len(m.attempts) == 2


def test_authentication_error_is_not_retried():
    clock = SimClock()
    m = model(clock, ["auth", None])
    with pytest.raises(AuthenticationFailed):
        retry(m, clock)
    assert len(m.attempts) == 1


def test_short_retry_after_is_honoured():
    clock = SimClock()
    m = model(clock, ["rate_limit", None], retry_after=3.0)
    retry(m, clock)
    assert m.attempts[1][0] >= 3.0  # the second attempt started no sooner than the server asked


def test_long_retry_after_gives_up_at_once():
    clock = SimClock()
    m = model(clock, ["rate_limit", None], retry_after=60.0)
    with pytest.raises(RateLimited):
        retry(m, clock)
    assert clock.now < 1 and len(m.attempts) == 1


def test_attempts_are_capped():
    clock = SimClock()
    m = model(clock, ["overloaded"] * 10)
    with pytest.raises(Overloaded):
        retry(m, clock, max_attempts=3)
    assert len(m.attempts) == 3


def test_retry_budget_runs_out():
    budget = RetryBudget(ratio=0.1, cap=2)
    assert [budget.allow_retry() for _ in range(3)] == [True, True, False]
    for _ in range(11):  # eleven requests at 0.1 each earn one more retry
        budget.record_request()
    assert budget.allow_retry()


def test_breaker_opens_then_probes_then_closes():
    clock = SimClock()
    breaker = CircuitBreaker(clock, threshold=2, cooldown=30)
    breaker.record_failure(); breaker.record_failure()
    assert breaker.state == "open" and not breaker.allow()
    clock.sleep(30)
    assert breaker.allow() and breaker.state == "half-open"
    assert not breaker.allow()  # only one probe at a time
    breaker.record_success()
    assert breaker.state == "closed" and breaker.allow()


def test_fallback_answers_when_primary_is_down():
    clock = SimClock()
    service = ResilientHelpline(model(clock, ["hang", "overloaded"]), clock, fallback=model(clock, [], "fallback"))
    outcome = service.answer("How long does a refund take?")
    assert outcome.source == "fallback" and "5 business days" in outcome.text


def test_degraded_mode_when_both_models_fail():
    clock = SimClock()
    service = ResilientHelpline(model(clock, ["overloaded"] * 2), clock, fallback=model(clock, ["overloaded"], "fallback"))
    assert service.answer("How much is express shipping?").source == "faq"
    service = ResilientHelpline(model(clock, ["overloaded"] * 2), clock, fallback=model(clock, ["overloaded"], "fallback"))
    assert service.answer("My order arrived with the wrong charger.").text == HANDOFF


def test_refusal_goes_to_a_person_without_retrying():
    clock = SimClock()
    primary = model(clock, ["refusal"])
    service = ResilientHelpline(primary, clock, fallback=model(clock, [], "fallback"))
    assert service.answer("How long does a refund take?").source == "handoff"
    assert len(primary.attempts) == 1


def test_truncated_reply_is_retried_with_a_higher_limit():
    clock = SimClock()
    primary = model(clock, ["truncated", None])
    outcome = ResilientHelpline(primary, clock).answer("How long does a refund take?")
    assert outcome.source == "primary" and outcome.text.endswith("approval.")
