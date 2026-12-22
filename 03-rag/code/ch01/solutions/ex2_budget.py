"""Exercise 2: the largest corpus you can paste whole, for a window and a budget.

Run from the code/ folder:  python -m ch01.solutions.ex2_budget
"""

from __future__ import annotations

from ..stages import INPUT_PRICE


def max_pasteable_tokens(window: int, budget_per_question: float, reserve: int = 20_000) -> int:
    """Tokens of corpus that fit the window (minus room for the question and the answer) and the budget."""
    by_window = window - reserve
    by_budget = int(budget_per_question / INPUT_PRICE * 1_000_000)
    return max(0, min(by_window, by_budget))


def main() -> None:
    filing = 30_000
    print(f"{'window':>10s} {'budget/question':>16s} {'corpus tokens':>14s} {'filings':>8s}  limited by")
    for window in [200_000, 1_000_000]:
        for budget in [0.01, 0.05, 0.50, 5.00]:
            tokens = max_pasteable_tokens(window, budget)
            limit = "window" if tokens == window - 20_000 else "budget"
            print(f"{window:10,d} {budget:16.2f} {tokens:14,d} {tokens // filing:8d}  {limit}")
    # At five cents a question you can paste 12,500 tokens: less than half of one filing.
    # The budget, not the window, is what rules out pasting for anything asked often.


if __name__ == "__main__":
    main()
