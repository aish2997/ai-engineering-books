"""Token and cost accounting: one ledger line per model call."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from common import Reply


@dataclass(frozen=True)
class Price:
    """US dollars per million tokens. Illustrative figures, not a provider's price list."""

    input: float
    output: float
    cached: float  # input tokens read from the prompt cache


PRICES = {
    "lexa-small": Price(input=0.50, output=2.50, cached=0.05),
    "lexa-large": Price(input=5.00, output=25.00, cached=0.50),
}
DEFAULT_PRICE = PRICES["lexa-large"]  # an unknown model is costed at the dearest rate


def cost(model: str, input_tokens: int, output_tokens: int, cached_tokens: int = 0) -> float:
    """`input_tokens` are the uncached ones; cached tokens are billed at their own rate."""
    p = PRICES.get(model, DEFAULT_PRICE)
    return (input_tokens * p.input + cached_tokens * p.cached + output_tokens * p.output) / 1_000_000


@dataclass(frozen=True)
class Entry:
    purpose: str  # "extract" or "qa"
    prompt: str  # prompt id and hash, e.g. "qa@v2:5859e97f"
    model: str
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    usd: float


@dataclass
class Ledger:
    entries: list[Entry] = field(default_factory=list)

    def record(self, reply: Reply, purpose: str, prompt: str) -> Entry:
        entry = Entry(purpose, prompt, reply.model, reply.input_tokens, reply.cached_tokens, reply.output_tokens,
                      cost(reply.model, reply.input_tokens, reply.output_tokens, reply.cached_tokens))
        self.entries.append(entry)
        return entry

    @property
    def usd(self) -> float:
        return sum(e.usd for e in self.entries)

    def summary(self) -> dict[str, dict[str, float]]:
        """Calls, tokens and dollars for each purpose."""
        out: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for e in self.entries:
            row = out[e.purpose]
            row["calls"] += 1
            row["input_tokens"] += e.input_tokens
            row["cached_tokens"] += e.cached_tokens
            row["output_tokens"] += e.output_tokens
            row["usd"] += e.usd
        return {purpose: dict(row) for purpose, row in out.items()}


def question_cost(model: str, prefix: int, rest: int, output: int, hit_rate: float = 0.0) -> float:
    """Expected cost of one question whose prompt is a cacheable `prefix` plus `rest` tokens."""
    cached = prefix * hit_rate
    return cost(model, round(prefix - cached + rest), output, round(cached))


if __name__ == "__main__":
    from .lexa import build

    lexa, _, _ = build()
    lexa.extract("msa-harbourline")
    for question in ["How long is the initial term?", "Can the price go up?",
                     "Can the Customer terminate for convenience, and what does it cost?",
                     "What audit rights does the Customer have?"]:
        lexa.clock.sleep(20)
        lexa.ask("msa-harbourline", question)
    print(f"{'purpose':<9}{'prompt':<22}{'model':<12}{'input':>7}{'cached':>8}{'output':>8}{'usd':>10}")
    for e in lexa.ledger.entries:
        print(f"{e.purpose:<9}{e.prompt:<22}{e.model:<12}{e.input_tokens:>7,}{e.cached_tokens:>8,}{e.output_tokens:>8,}{e.usd:>10.5f}")
    for purpose, row in lexa.ledger.summary().items():
        print(f"{purpose}: {row['calls']:.0f} calls, ${row['usd']:.4f}")
    print(f"total: ${lexa.ledger.usd:.4f}")

    print("\nOne question on a 60,000-token contract, large model, 150 output tokens:")
    for label, usd in [
        ("whole contract, no caching", question_cost("lexa-large", 60_000, 300, 150)),
        ("whole contract, cached, 90% hits", question_cost("lexa-large", 60_000, 300, 150, hit_rate=0.9)),
        ("whole contract, cached, 20% hits", question_cost("lexa-large", 60_000, 300, 150, hit_rate=0.2)),
        ("selected clauses (1,500 tokens)", question_cost("lexa-large", 0, 1_800, 150)),
    ]:
        print(f"  {label:<34}${usd:.4f}   ${usd * 40_000:>9,.0f} a month at 40,000 questions")
