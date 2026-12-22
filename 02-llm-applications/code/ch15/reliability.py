"""Retries with backoff, a deadline, a circuit breaker and a fallback model."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Iterator, Sequence, TypeVar

from common import Message, Model, Reply, ToolSpec, user

from .simulated import InvalidRequest, ModelError, RateLimited, SimClock

R = TypeVar("R")


class Unavailable(Exception):
    """Every model failed. The caller decides what the user sees."""


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3  # per model, including the first try
    base_delay: float = 1.0  # backoff is a random wait up to base * 2^(attempt - 1) ...
    max_delay: float = 8.0  # ... but never more than this
    deadline: float = 30.0  # seconds one request may spend before we stop retrying
    breaker_after: int = 3  # consecutive failed attempts that open the circuit
    breaker_cooldown: float = 60.0  # seconds the primary is skipped once it is open


class ReliableModel:
    """A model made of a primary and an optional fallback, with the same interface."""

    def __init__(self, primary: Model, fallback: Model | None, clock: SimClock,
                 policy: RetryPolicy = RetryPolicy(), seed: int = 0) -> None:
        self.primary, self.fallback, self.clock, self.policy = primary, fallback, clock, policy
        self.rng = random.Random(seed)  # seeded so the book's output is repeatable
        self.log: list[str] = []
        self._failures = 0  # consecutive failed attempts on the primary
        self._open_until = 0.0

    def _note(self, text: str) -> None:
        self.log.append(f"t={self.clock.now():6.1f}s  {text}")

    def _attempts(self, model: Model, fn: Callable[[Model], R], started: float, is_primary: bool) -> R:
        name = getattr(model, "name", "model")
        for attempt in range(1, self.policy.max_attempts + 1):
            try:
                result = fn(model)
                if is_primary:
                    self._failures = 0
                self._note(f"{name} attempt {attempt}: ok")
                return result
            except ModelError as err:
                self._note(f"{name} attempt {attempt}: {type(err).__name__} {err}".rstrip())
                if isinstance(err, InvalidRequest):
                    raise  # our request is wrong; no other attempt or model will accept it
                if is_primary:
                    self._failures += 1
                    if self._failures >= self.policy.breaker_after:
                        self._open_until = self.clock.now() + self.policy.breaker_cooldown
                        self._note(f"circuit open: skipping {name} for {self.policy.breaker_cooldown:.0f}s")
                        raise
                if not err.retryable or attempt == self.policy.max_attempts:
                    raise
                delay = self.rng.uniform(0, min(self.policy.max_delay, self.policy.base_delay * 2 ** (attempt - 1)))
                if isinstance(err, RateLimited) and err.retry_after:
                    delay = max(delay, err.retry_after)  # the server told us how long to wait
                timeout = getattr(model, "timeout", 0.0)
                if self.clock.now() + delay + timeout - started > self.policy.deadline:
                    self._note(f"another attempt on {name} could pass the {self.policy.deadline:.0f}s deadline")
                    raise
                self.clock.sleep(delay)
        raise AssertionError("unreachable")

    def _run(self, fn: Callable[[Model], R]) -> R:
        started = self.clock.now()
        if self.clock.now() < self._open_until:
            self._note("circuit open: primary skipped")
        else:
            try:
                return self._attempts(self.primary, fn, started, is_primary=True)
            except InvalidRequest:
                raise
            except ModelError:
                pass
        if self.fallback is not None:
            try:
                return self._attempts(self.fallback, fn, started, is_primary=False)
            except ModelError:
                pass
        raise Unavailable("no model answered")

    def chat(self, messages: Sequence[Message], system: str = "", tools: Sequence[ToolSpec] | None = None,
             max_tokens: int = 16000) -> Reply:
        return self._run(lambda m: m.chat(messages, system=system, tools=tools, max_tokens=max_tokens))

    def complete(self, prompt: str, system: str = "", max_tokens: int = 16000) -> Reply:
        return self.chat([user(prompt)], system=system, max_tokens=max_tokens)

    def stream(self, messages: Sequence[Message], system: str = "", tools: Sequence[ToolSpec] | None = None,
               max_tokens: int = 16000) -> Iterator[str]:
        """Retry and fall back until the first chunk arrives. After that, a failure is the caller's."""

        def start(model: Model) -> tuple[Model, Iterator[str], str]:
            chunks = iter(model.stream(messages, system=system, tools=tools, max_tokens=max_tokens))
            return model, chunks, next(chunks, "")

        model, chunks, first = self._run(start)
        yield first
        yield from chunks
        self.last_reply = model.last_reply

