"""Prompt-cache accounting, simulated locally.

A provider's prompt cache stores the model's processed state for a prefix of
your request. This file models the bookkeeping, not the model: given the
requests an agent sent, in order, it works out how many tokens of each would
have been read from the cache, written to it, or processed at full price.

A request is a list of text blocks in the order the provider renders them:
tool definitions, system prompt, then one block per message. A breakpoint is
the index of a block marked "cache up to here". The rules follow Anthropic's
prompt caching documentation as checked on 1 December 2026:

* a cache entry is keyed by the exact content of everything up to a breakpoint;
* a request reads the longest earlier entry found by walking back from each of
  its breakpoints, at most `lookback` blocks, and writes from there to its
  last breakpoint;
* an entry lives for `ttl_seconds` and a read renews it;
* prefixes shorter than `min_tokens` are not cached.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Iterable, Sequence

from common import estimate_tokens


@dataclass(frozen=True)
class Prices:
    """Dollars per million tokens, and cache prices as multiples of the input price."""

    input: float
    output: float
    write: float = 1.25  # 5-minute cache write; a 1-hour write is 2.0
    read: float = 0.10


# https://platform.claude.com/docs/en/build-with-claude/prompt-caching, checked 1 December 2026.
STANDARD = Prices(input=4.00, output=20.00)  # the general multipliers: write 1.25x, read 0.1x
OPUS_5_5 = Prices(input=4.00, output=20.00, read=0.05)  # this model's reads are 0.05x


@dataclass
class Usage:
    """The three input-token counts a provider reports for one request."""

    read: int  # cache_read_input_tokens
    write: int  # cache_creation_input_tokens
    uncached: int  # input_tokens

    @property
    def total(self) -> int:
        return self.read + self.write + self.uncached


class PromptCache:
    def __init__(self, ttl_seconds: float = 300, min_tokens: int = 512, lookback: int = 20) -> None:
        self.ttl_seconds = ttl_seconds
        self.min_tokens = min_tokens
        self.lookback = lookback
        self.entries: dict[str, float] = {}  # hash of a prefix -> time it expires

    def request(self, blocks: Sequence[str], breakpoints: Iterable[int] | None = None, now: float = 0.0) -> Usage:
        """Account for one request. Default breakpoints: the system prompt and the last block."""
        marks = sorted(set(breakpoints if breakpoints is not None else (1, len(blocks) - 1)))
        tokens = [estimate_tokens(b) for b in blocks]
        prefix_hash, running = [], hashlib.sha256()
        for block in blocks:
            running.update(block.encode() + b"\x00")
            prefix_hash.append(running.hexdigest())

        hit = -1  # index of the last block served from the cache
        for mark in reversed(marks):
            window = range(mark, max(mark - self.lookback, -1), -1)
            hit = next((i for i in window if self.entries.get(prefix_hash[i], -1.0) > now), -1)
            if hit >= 0:
                break
        usage = Usage(read=sum(tokens[: hit + 1]), write=sum(tokens[hit + 1 : marks[-1] + 1]), uncached=sum(tokens[marks[-1] + 1 :]))

        for i in ([hit] if hit >= 0 else []) + marks:  # renew what was read, store what was written
            if sum(tokens[: i + 1]) >= self.min_tokens:
                self.entries[prefix_hash[i]] = now + self.ttl_seconds
        return usage


def replay(requests: Sequence[Sequence[str]], seconds_between: float = 5.0, pauses: dict[int, float] | None = None, **cache_options: float) -> list[Usage]:
    """Send `requests` through a fresh cache. `pauses` adds a wait before request number n (1-based)."""
    cache, now, out = PromptCache(**cache_options), 0.0, []
    for number, blocks in enumerate(requests, start=1):
        now += seconds_between + (pauses or {}).get(number, 0.0)
        out.append(cache.request(blocks, now=now))
    return out


def input_cost(usages: Sequence[Usage], prices: Prices, cached: bool = True) -> float:
    """Dollars for the input side of these requests."""
    if not cached:
        return sum(u.total for u in usages) * prices.input / 1e6
    weighted = sum(u.read * prices.read + u.write * prices.write + u.uncached for u in usages)
    return weighted * prices.input / 1e6
