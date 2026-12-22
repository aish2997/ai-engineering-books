"""A local simulator of a provider's prompt cache.

Give it requests in time order. For each one it reports how many prompt
tokens were read from the cache, written to it, and processed uncached, using
the rules Anthropic documents: exact-prefix matching, writes only at
breakpoints, a lookback of 20 blocks, a minimum cacheable length, and a time
to live that a read refreshes.

It leaves out: caches being separate per model and workspace, parallel
requests (an entry is readable only once the first response has started), and
the detail that a run of tool calls counts as one lookback position.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Sequence

from common import estimate_tokens

from ch08.pricing import Usage

TTL_SECONDS = {"5m": 300, "1h": 3600}
MAX_BREAKPOINTS = 4
LOOKBACK = 20


@dataclass(frozen=True)
class Block:
    """One piece of a prompt, in the order the provider lays it out
    (tools, then system, then messages).

    `tokens` may be given for a large document you do not want to type out;
    otherwise it is estimated from the text. `cache` marks a breakpoint: the
    prompt from its start to the end of this block may be stored and reused.
    """

    text: str
    tokens: int = 0
    cache: str = ""  # "", "5m" or "1h"

    @property
    def size(self) -> int:
        return self.tokens or estimate_tokens(self.text)


def auto(blocks: Sequence[Block], ttl: str = "5m") -> list[Block]:
    """Automatic caching: one breakpoint, on the last block of the request."""
    *head, last = blocks
    return [*head, Block(last.text, last.tokens, ttl)]


class PromptCache:
    def __init__(self, min_tokens: int = 512) -> None:
        self.min_tokens = min_tokens
        self.entries: dict[str, tuple[float, str]] = {}  # prefix hash -> (expires at, ttl)

    def send(self, at: float, blocks: Sequence[Block], output_tokens: int = 0) -> Usage:
        """Process one request arriving `at` seconds and return its usage."""
        breakpoints = [i for i, b in enumerate(blocks) if b.cache]
        if len(breakpoints) > MAX_BREAKPOINTS:
            raise ValueError(f"{len(breakpoints)} breakpoints; the limit is {MAX_BREAKPOINTS}")

        # The hash and token count of the prompt up to and including each block.
        keys, sizes, digest, total = [], [], hashlib.sha256(), 0
        for block in blocks:
            digest.update(block.text.encode() + b"\x00")
            total += block.size
            keys.append(digest.hexdigest())
            sizes.append(total)

        # Read: from each breakpoint, newest first, look back for a live entry.
        read_upto = -1
        for bp in reversed(breakpoints):
            for pos in range(bp, max(bp - LOOKBACK, -1), -1):
                expires, ttl = self.entries.get(keys[pos], (0.0, ""))
                if expires > at:
                    self.entries[keys[pos]] = (at + TTL_SECONDS[ttl], ttl)  # a read refreshes the entry
                    read_upto = pos
                    break
            if read_upto >= 0:
                break
        read = sizes[read_upto] if read_upto >= 0 else 0

        # Write: every breakpoint past the point we read up to stores a new entry.
        usage = Usage(output=output_tokens, cache_read=read)
        written_upto = read
        for bp in breakpoints:
            if bp <= read_upto or sizes[bp] < self.min_tokens:
                continue
            ttl = blocks[bp].cache
            self.entries[keys[bp]] = (at + TTL_SECONDS[ttl], ttl)
            if ttl == "1h":
                usage.cache_write_1h += sizes[bp] - written_upto
            else:
                usage.cache_write_5m += sizes[bp] - written_upto
            written_upto = sizes[bp]
        usage.input = total - written_upto
        return usage


def replay(requests: Sequence[tuple[float, Sequence[Block], int]], min_tokens: int = 512) -> list[Usage]:
    """Run (time, blocks, output_tokens) requests through a fresh cache."""
    cache = PromptCache(min_tokens)
    return [cache.send(at, blocks, out) for at, blocks, out in sorted(requests, key=lambda r: r[0])]


def total(usages: Sequence[Usage]) -> Usage:
    out = Usage()
    for u in usages:
        out = out + u
    return out
