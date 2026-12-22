"""A model wrapper that injects failures on a simulated clock.

Wrap any model from common/llm.py. Each call takes `latency` simulated seconds
and then either returns the inner model's reply or fails in a chosen way.

Faults come from two places, checked in this order:
  * `faults`: an explicit list, one entry per call (None means "no fault"),
    for tests that need an exact sequence;
  * `schedule`: a function (now, rng) -> fault, for time-based behaviour such
    as an outage window.

Fault kinds: "hang", "slow", "rate_limit", "overloaded", "auth", "truncated",
"invalid", "refusal", "stream_dies".
"""
from __future__ import annotations

import random
from typing import Callable, Iterator, Sequence

from ch14.clock import SimClock
from ch14.errors import AuthenticationFailed, ModelTimeout, Overloaded, RateLimited, StreamInterrupted
from common.llm import Message, Model, Reply, ToolSpec

SDK_DEFAULT_TIMEOUT = 600.0  # what you wait for a hung call if you never set a timeout
Schedule = Callable[[float, random.Random], "str | None"]


class FaultyModel:
    def __init__(
        self,
        inner: Model,
        clock: SimClock,
        name: str = "primary",
        latency: float = 2.0,
        faults: Sequence[str | None] = (),
        schedule: Schedule | None = None,
        retry_after: float | None = 20.0,
        seed: int = 0,
    ) -> None:
        self.inner, self.clock, self.name, self.latency = inner, clock, name, latency
        self.faults = list(faults)
        self.schedule = schedule
        self.retry_after = retry_after
        self.rng = random.Random(seed)
        self.attempts: list[tuple[float, str]] = []  # (time, what happened), for counting load

    def _next_fault(self) -> str | None:
        if self.faults:
            return self.faults.pop(0)
        return self.schedule(self.clock.now, self.rng) if self.schedule else None

    def chat(
        self,
        messages: Sequence[Message],
        system: str = "",
        tools: Sequence[ToolSpec] | None = None,
        max_tokens: int = 16000,
        timeout: float | None = None,
    ) -> Reply:
        fault = self._next_fault()
        self.attempts.append((self.clock.now, fault or "ok"))
        limit = timeout if timeout is not None else SDK_DEFAULT_TIMEOUT
        duration = {"hang": float("inf"), "slow": self.latency * 10}.get(fault or "", self.latency)
        if fault in ("rate_limit", "overloaded", "auth"):
            self.clock.sleep(0.1)  # errors from the service come back quickly
            if fault == "rate_limit":
                raise RateLimited(self.retry_after)
            raise Overloaded("overloaded") if fault == "overloaded" else AuthenticationFailed("invalid API key")
        if duration > limit:
            self.clock.sleep(limit)
            raise ModelTimeout(f"no response after {limit:.0f}s")
        self.clock.sleep(duration)

        reply = self.inner.chat(messages, system=system, tools=tools, max_tokens=max_tokens)
        reply.model = self.name
        if fault == "truncated":
            reply.text, reply.stop_reason = reply.text[: len(reply.text) // 2], "max_tokens"
        elif fault == "invalid":
            reply.text = 'Sure! Here is the JSON you asked for: {"answer": "' + reply.text[:20]
        elif fault == "refusal":
            reply.text, reply.stop_reason = "", "refusal"
        return reply

    def stream(self, messages: Sequence[Message], system: str = "", timeout: float | None = None) -> Iterator[str]:
        """Yield the reply a word at a time; with "stream_dies", fail halfway through."""
        fault = self._next_fault()
        dies = fault == "stream_dies"
        self.faults.insert(0, None if dies else fault)  # let chat() apply any other fault
        reply = self.chat(messages, system=system, timeout=timeout)
        words = reply.text.split(" ")
        sent: list[str] = []
        for i, word in enumerate(words):
            if dies and i == len(words) // 2:
                raise StreamInterrupted("".join(sent))
            sent.append(word if i == len(words) - 1 else word + " ")
            self.clock.sleep(0.05)
            yield sent[-1]
        self.last_reply = reply


def outage(start: float, end: float, hang_share: float = 0.5, background: float = 0.0) -> Schedule:
    """Between `start` and `end` every call fails: some hang, the rest return 'overloaded'.

    Outside the window a share `background` of calls fail with 'overloaded', as on a normal day.
    """

    def schedule(now: float, rng: random.Random) -> str | None:
        roll = rng.random()
        if start <= now < end:
            return "hang" if roll < hang_share else "overloaded"
        return "overloaded" if roll < background else None

    return schedule


def flaky(start: float, end: float, share: float, fault: str = "rate_limit") -> Schedule:
    """Between `start` and `end` a share of calls fail with `fault`."""
    return lambda now, rng: fault if start <= now < end and rng.random() < share else None
