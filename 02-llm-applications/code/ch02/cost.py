"""Turn a reply's usage into dollars.

Run from the code/ folder:  python -m ch02.cost
"""

from __future__ import annotations

from dataclasses import dataclass

from ch02.helpline import SYSTEM, helpline_model
from common import Reply, user


@dataclass(frozen=True)
class Price:
    """US dollars per million tokens."""

    input: float
    output: float
    cached_input: float


# Anthropic's published API prices, read on 1 December 2026 from
# https://platform.claude.com/docs/en/about-claude/models/overview and the
# pricing page next to it. Check them before you rely on them.
PRICES = {
    "claude-opus-5-5": Price(input=4.00, output=20.00, cached_input=0.20),
    "claude-sonnet-5-5": Price(input=2.00, output=10.00, cached_input=0.10),
}
# The scripted model has no price. Costing it as the book's default live
# model keeps the arithmetic realistic.
DEFAULT_PRICE = PRICES["claude-opus-5-5"]


def cost_usd(reply: Reply, price: Price | None = None) -> float:
    """Cost of one call. `input_tokens` here excludes the tokens read from the cache."""
    price = price or PRICES.get(reply.model, DEFAULT_PRICE)
    return (
        reply.input_tokens * price.input
        + reply.cached_tokens * price.cached_input
        + reply.output_tokens * price.output
    ) / 1_000_000


def main() -> None:
    model = helpline_model()
    reply = model.chat([user("How long does standard shipping take?")], system=SYSTEM)
    one = cost_usd(reply)
    print(f"usage: {reply.input_tokens} input + {reply.output_tokens} output tokens")
    print(f"cost of this call:         ${one:.6f}")
    print(f"cost of 50,000 such calls: ${one * 50_000:,.2f}")
    share = reply.input_tokens * DEFAULT_PRICE.input / 1_000_000 / one
    print(f"share of the cost that is input: {share:.0%}")


if __name__ == "__main__":
    main()
