"""The context window as a budget: what is in a request, and does it fit.

Run from the code/ folder:  python -m ch06.budget
"""

from __future__ import annotations

from dataclasses import dataclass, field

from common import estimate_tokens

from .context import QUOTE_FIRST, SYSTEM
from .contract import load_text


class OverBudget(Exception):
    pass


@dataclass
class Budget:
    """Token counts for the parts of one request, checked against a context window."""

    window: int
    reserved_for_output: int
    parts: dict[str, int] = field(default_factory=dict)

    def add(self, name: str, tokens: int) -> None:
        self.parts[name] = self.parts.get(name, 0) + tokens

    @property
    def input_tokens(self) -> int:
        return sum(self.parts.values())

    @property
    def remaining(self) -> int:
        return self.window - self.reserved_for_output - self.input_tokens

    def check(self) -> None:
        if self.remaining < 0:
            raise OverBudget(f"over the window by {-self.remaining:,} tokens")

    def report(self) -> str:
        rows = list(self.parts.items()) + [("reserved for the output", self.reserved_for_output)]
        lines = [f"  {name:<28}{tokens:>9,}  {tokens / self.window:>6.1%}" for name, tokens in rows]
        used = self.input_tokens + self.reserved_for_output
        lines.append(f"  {'total':<28}{used:>9,}  {used / self.window:>6.1%} of a {self.window:,}-token window")
        return "\n".join(lines)


def lexa_request(window: int, contract_tokens: int) -> Budget:
    budget = Budget(window=window, reserved_for_output=2_000)
    budget.add("instructions", estimate_tokens(SYSTEM + QUOTE_FIRST))
    budget.add("worked examples (3)", 900)
    budget.add("contract", contract_tokens)
    budget.add("conversation so far (6 turns)", 1_800)
    budget.add("question", 30)
    return budget


def main() -> None:
    short = estimate_tokens(load_text())
    full = 90 * 2_250  # 90 pages at the middle of the documented 1,500-3,000 tokens of text per page
    for label, window, tokens in [
        ("The book's 25-clause contract, 200,000-token window", 200_000, short),
        ("A 90-page contract, 200,000-token window", 200_000, full),
        ("A 90-page contract, 1,000,000-token window", 1_000_000, full),
    ]:
        budget = lexa_request(window, tokens)
        print(label)
        print(budget.report())
        try:
            budget.check()
            print(f"  fits, {budget.remaining:,} tokens to spare\n")
        except OverBudget as error:
            print(f"  DOES NOT FIT: {error}\n")


if __name__ == "__main__":
    main()
