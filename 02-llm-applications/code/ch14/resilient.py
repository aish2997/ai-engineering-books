"""The defensive pieces: reply checks, backoff with jitter, a retry budget, a circuit breaker."""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable

from ch14.clock import SimClock
from ch14.errors import ModelError, RateLimited, UnusableReply
from common.llm import Reply


def check_reply(reply: Reply) -> Reply:
    """Raise unless the reply finished normally and has content. Call before using any reply."""
    if reply.stop_reason == "refusal":
        raise UnusableReply("refusal", retryable=False)  # asking again gets the same answer
    if reply.stop_reason == "max_tokens":
        raise UnusableReply("truncated", retryable=True)  # worth one more try with a higher limit
    if not reply.text.strip() and not reply.tool_calls:
        raise UnusableReply("empty", retryable=True)
    return reply


@dataclass
class RetryPolicy:
    max_attempts: int = 3
    base: float = 0.5  # seconds; the ceiling of the first wait
    cap: float = 8.0  # no wait is longer than this
    max_retry_after: float = 5.0  # a server asking for longer than this is telling you to go elsewhere
    jitter: bool = True


def backoff_delay(retry_number: int, policy: RetryPolicy, rng: random.Random) -> float:
    """Exponential backoff with full jitter: a random wait between 0 and the exponential ceiling."""
    ceiling = min(policy.cap, policy.base * 2 ** (retry_number - 1))
    return rng.uniform(0, ceiling) if policy.jitter else ceiling


class RetryBudget:
    """Caps retries as a share of traffic.

    Every request deposits `ratio` of a token; every retry spends a whole one.
    With ratio=0.1, retries can add at most about 10% to the load you send,
    however many calls are failing.
    """

    def __init__(self, ratio: float = 0.1, cap: float = 10.0) -> None:
        self.ratio, self.cap, self.tokens = ratio, cap, cap
        self.denied = 0

    def record_request(self) -> None:
        self.tokens = min(self.cap, self.tokens + self.ratio)

    def allow_retry(self) -> bool:
        if self.tokens >= 1:
            self.tokens -= 1
            return True
        self.denied += 1
        return False


def call_with_retry(
    call: Callable[[int], Reply],
    clock: SimClock,
    policy: RetryPolicy,
    rng: random.Random,
    budget: RetryBudget | None = None,
    on_attempt: Callable[[int, str, float], None] | None = None,
) -> Reply:
    """Run `call(attempt)` until it returns, the error is not retryable, or attempts run out."""
    if budget:
        budget.record_request()
    for attempt in range(1, policy.max_attempts + 1):
        started = clock.now
        try:
            reply = check_reply(call(attempt))
            if on_attempt:
                on_attempt(attempt, "ok", clock.now - started)
            return reply
        except ModelError as error:
            if on_attempt:
                on_attempt(attempt, _label(error), clock.now - started)
            if not error.retryable or attempt == policy.max_attempts:
                raise
            delay = backoff_delay(attempt, policy, rng)
            if isinstance(error, RateLimited) and error.retry_after is not None:
                if error.retry_after > policy.max_retry_after:
                    raise  # too long to keep a user waiting; let the caller fall back
                delay = max(delay, error.retry_after)  # never sooner than the server asked
            if budget and not budget.allow_retry():
                raise
            clock.sleep(delay)
    raise AssertionError("unreachable")


def _label(error: ModelError) -> str:
    return error.problem if isinstance(error, UnusableReply) else type(error).__name__


class CircuitBreaker:
    """Stops calling a model that keeps failing, and probes it now and then.

    closed: calls go through. After `threshold` failures in a row it opens.
    open: calls are refused at once. After `cooldown` seconds one probe is let through.
    half-open: the probe is in flight. Success closes the breaker; failure reopens it.
    """

    def __init__(self, clock: SimClock, threshold: int = 5, cooldown: float = 30.0) -> None:
        self.clock, self.threshold, self.cooldown = clock, threshold, cooldown
        self.state = "closed"
        self.failures = 0
        self.opened_at = 0.0
        self.transitions: list[tuple[float, str]] = []

    def allow(self) -> bool:
        if self.state == "open" and self.clock.now - self.opened_at >= self.cooldown:
            self._set("half-open")
            return True
        return self.state == "closed"

    def record_success(self) -> None:
        self.failures = 0
        if self.state != "closed":
            self._set("closed")

    def record_failure(self) -> None:
        self.failures += 1
        if self.state == "half-open" or (self.state == "closed" and self.failures >= self.threshold):
            self.opened_at = self.clock.now
            self._set("open")

    def _set(self, state: str) -> None:
        self.state = state
        self.transitions.append((self.clock.now, state))
