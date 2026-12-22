"""Prices and the cost of one request.

The numbers are US dollars per million tokens, copied from Anthropic's pricing
page (https://platform.claude.com/docs/en/about-claude/pricing) on
1 December 2026. They will change. Everything else in this chapter takes a
`Price`, so updating this table updates every calculation.
"""

from __future__ import annotations

from dataclasses import dataclass

PRICES_CHECKED = "1 December 2026"
MILLION = 1_000_000


@dataclass(frozen=True)
class Price:
    model: str
    input: float           # uncached input
    output: float
    cache_write_5m: float  # writing a prefix to the 5-minute cache
    cache_write_1h: float  # writing a prefix to the 1-hour cache
    cache_read: float      # reading a cached prefix
    batch_discount: float = 0.5  # the Batch API charges this share of every price

    @property
    def write_multiplier(self) -> float:
        return self.cache_write_5m / self.input

    @property
    def read_multiplier(self) -> float:
        return self.cache_read / self.input


OPUS = Price("claude-opus-5-5", input=4.00, output=20.00, cache_write_5m=5.00, cache_write_1h=8.00, cache_read=0.20)
SONNET = Price("claude-sonnet-5-5", input=2.00, output=10.00, cache_write_5m=2.50, cache_write_1h=4.00, cache_read=0.10)
# Claude Haiku 5.5 has a higher price list for prompts over 100,000 tokens; these are the prices below that.
HAIKU = Price("claude-haiku-5-5", input=0.10, output=0.50, cache_write_5m=0.125, cache_write_1h=0.20, cache_read=0.01)
PRICES = {p.model: p for p in (OPUS, SONNET, HAIKU)}


@dataclass
class Usage:
    """Token counts for one request, or a sum over many.

    `input` is the uncached input only, as in Anthropic's `usage.input_tokens`.
    The whole prompt is input + cache_write_5m + cache_write_1h + cache_read.
    """

    input: int = 0
    output: int = 0
    cache_write_5m: int = 0
    cache_write_1h: int = 0
    cache_read: int = 0

    @property
    def prompt_tokens(self) -> int:
        return self.input + self.cache_write_5m + self.cache_write_1h + self.cache_read

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(self.input + other.input, self.output + other.output,
                     self.cache_write_5m + other.cache_write_5m,
                     self.cache_write_1h + other.cache_write_1h, self.cache_read + other.cache_read)


def cost(usage: Usage, price: Price, batch: bool = False) -> float:
    """Dollars for this usage at these prices."""
    dollars = (
        usage.input * price.input
        + usage.cache_write_5m * price.cache_write_5m
        + usage.cache_write_1h * price.cache_write_1h
        + usage.cache_read * price.cache_read
        + usage.output * price.output
    ) / MILLION
    return dollars * (price.batch_discount if batch else 1.0)


def from_anthropic(usage: object) -> Usage:
    """Anthropic reports the three kinds of input separately."""
    creation = getattr(usage, "cache_creation", None)
    write_1h = getattr(creation, "ephemeral_1h_input_tokens", 0) or 0
    write_all = getattr(usage, "cache_creation_input_tokens", 0) or 0
    return Usage(input=usage.input_tokens, output=usage.output_tokens,
                 cache_write_5m=write_all - write_1h, cache_write_1h=write_1h,
                 cache_read=getattr(usage, "cache_read_input_tokens", 0) or 0)


def from_openai(input_tokens: int, cached_tokens: int, cache_write_tokens: int, output_tokens: int) -> Usage:
    """OpenAI's `input_tokens` is the whole prompt; cached and written tokens are parts of it.
    (Write tokens are put in the 5-minute column here; OpenAI's lifetimes and rates are its own.)"""
    return Usage(input=input_tokens - cached_tokens - cache_write_tokens, output=output_tokens,
                 cache_write_5m=cache_write_tokens, cache_read=cached_tokens)
