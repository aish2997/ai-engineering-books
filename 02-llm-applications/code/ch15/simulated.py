"""What the shared ScriptedModel lacks: time, failures and a prompt cache.

`SimModel` wraps a scripted model and adds a simulated clock (nothing here
really sleeps), a latency for each call, a timeout, injected faults, an
outage window and a provider-style prompt cache keyed on the system prompt.
All the figures are the book's illustration, not any provider's.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Sequence

from common import Message, Reply, ScriptedModel, ToolSpec, estimate_tokens, user


class SimClock:
    def __init__(self) -> None:
        self.t = 0.0

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += seconds


class ModelError(Exception):
    retryable = False


class ModelTimeout(ModelError):
    retryable = True


class Overloaded(ModelError):
    retryable = True


class RateLimited(ModelError):
    retryable = True

    def __init__(self, retry_after: float | None = None) -> None:
        super().__init__(f"retry after {retry_after}s" if retry_after else "")
        self.retry_after = retry_after


class AuthError(ModelError):
    pass


class InvalidRequest(ModelError):
    pass


@dataclass(frozen=True)
class Tier:
    name: str
    first_token_s: float  # seconds before the first output token
    per_token_s: float  # seconds for each output token after that


SMALL = Tier("lexa-small", first_token_s=0.3, per_token_s=0.004)
LARGE = Tier("lexa-large", first_token_s=1.0, per_token_s=0.012)
CACHE_MIN_TOKENS = 1_024  # shorter prefixes are not cached
CACHE_TTL_S = 300.0


class SimModel:
    def __init__(self, inner: ScriptedModel, tier: Tier, clock: SimClock, timeout: float = 15.0) -> None:
        self.inner, self.tier, self.clock, self.timeout = inner, tier, clock, timeout
        self.name = tier.name
        self.fail_next: list[Exception | str] = []  # an exception, or "hang", per upcoming call
        self.outage: tuple[float, float] | None = None  # the model hangs between these times
        self.drop_stream_after: int | None = None  # break the next stream after n chunks
        self._cache: dict[str, float] = {}  # system prompt -> time the entry expires

    def _fault(self) -> None:
        fault = self.fail_next.pop(0) if self.fail_next else None
        if fault is None and self.outage and self.outage[0] <= self.clock.now() < self.outage[1]:
            fault = "hang"
        if fault == "hang":
            self.clock.sleep(self.timeout)
            raise ModelTimeout(f"no response after {self.timeout:.0f}s")
        if isinstance(fault, Exception):
            self.clock.sleep(0.2)
            raise fault

    def _cached_tokens(self, system: str) -> int:
        """Tokens of the prefix read from the cache: all of it on a hit, none on a miss."""
        size, now = estimate_tokens(system), self.clock.now()
        if size < CACHE_MIN_TOKENS:
            return 0
        hit = self._cache.get(system, -1.0) > now
        self._cache[system] = now + CACHE_TTL_S  # a write, or a refresh on a hit
        return size if hit else 0

    def _reply(self, messages: Sequence[Message], system: str, tools: Sequence[ToolSpec] | None, max_tokens: int) -> Reply:
        self._fault()
        reply = self.inner.chat(messages, system=system, tools=tools, max_tokens=max_tokens)
        reply.model = self.name
        if reply.output_tokens > max_tokens:  # the scripted model ignores the limit; apply it here
            reply.text = reply.text[: max_tokens * 4]
            reply.output_tokens, reply.stop_reason = max_tokens, "max_tokens"
        # Same convention as the Anthropic API: input_tokens excludes the cached ones.
        reply.cached_tokens = self._cached_tokens(system)
        reply.input_tokens -= reply.cached_tokens
        return reply

    def chat(self, messages: Sequence[Message], system: str = "", tools: Sequence[ToolSpec] | None = None,
             max_tokens: int = 16000) -> Reply:
        reply = self._reply(messages, system, tools, max_tokens)
        latency = self.tier.first_token_s + self.tier.per_token_s * reply.output_tokens
        if latency > self.timeout:
            self.clock.sleep(self.timeout)
            raise ModelTimeout(f"no response after {self.timeout:.0f}s")
        self.clock.sleep(latency)
        return reply

    def complete(self, prompt: str, system: str = "", max_tokens: int = 16000) -> Reply:
        return self.chat([user(prompt)], system=system, max_tokens=max_tokens)

    def stream(self, messages: Sequence[Message], system: str = "", tools: Sequence[ToolSpec] | None = None,
               max_tokens: int = 16000) -> Iterator[str]:
        reply = self._reply(messages, system, tools, max_tokens)
        self.clock.sleep(self.tier.first_token_s)
        words = reply.text.split(" ")
        for i, word in enumerate(words):
            if self.drop_stream_after is not None and i >= self.drop_stream_after:
                self.drop_stream_after = None
                raise Overloaded("connection closed mid-stream")
            self.clock.sleep(self.tier.per_token_s * max(1, estimate_tokens(word)))
            yield word if i == len(words) - 1 else word + " "
        self.last_reply = reply
