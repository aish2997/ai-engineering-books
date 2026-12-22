"""Retries with exponential backoff, and the rule for what to retry."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Any, Callable

from agentkit import Tool, ToolError

from .shop import Timeout


@dataclass
class RetryPolicy:
    max_attempts: int = 4
    initial_delay: float = 1.0  # seconds before the second attempt
    backoff: float = 2.0  # each delay is this many times the one before
    max_delay: float = 30.0
    jitter: float = 0.25  # spread each delay by up to +/- 25%
    retry_on: tuple[type[Exception], ...] = (Timeout, ConnectionError)

    def delay(self, attempt: int, rng: random.Random) -> float:
        """Seconds to wait after failed attempt number `attempt` (1-based)."""
        base = min(self.initial_delay * self.backoff ** (attempt - 1), self.max_delay)
        return round(base * (1 + rng.uniform(-self.jitter, self.jitter)), 2)


def call_with_retry(
    fn: Callable[[], Any],
    policy: RetryPolicy,
    sleep: Callable[[float], None] = time.sleep,
    rng: random.Random | None = None,
    log: Callable[[str], None] = lambda text: None,
) -> Any:
    rng = rng or random.Random()
    for attempt in range(1, policy.max_attempts + 1):
        try:
            return fn()
        except policy.retry_on as exc:
            if attempt == policy.max_attempts:
                raise ToolError(f"{exc} (gave up after {attempt} attempts)") from exc
            wait = policy.delay(attempt, rng)
            log(f"attempt {attempt} failed: {exc}; retrying in {wait:.2f}s")
            sleep(wait)
        # Anything else (a bad order id, an amount over the limit) is not
        # caught here: the same request would fail the same way again.


def with_retry(t: Tool, policy: RetryPolicy, **options: Any) -> Tool:
    """The same tool, retried in code before the model ever sees a timeout."""

    def fn(**args: Any) -> Any:
        return call_with_retry(lambda: t.fn(**args), policy, **options)

    return Tool(t.name, t.description, t.input_schema, fn)
