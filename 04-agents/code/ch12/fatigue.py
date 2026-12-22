"""How many questions does each gate ask, and how many of them needed a person?

Replays 80 refund proposals (generated, with a fixed seed) through three
gates. The proposals and their error rates are the book's illustration.

Run from the code/ folder:  python -m ch12.fatigue
"""

from __future__ import annotations

import random
from dataclasses import dataclass

LIMIT, FEE, WINDOW = 200.00, 0.15, 30


@dataclass
class Proposal:
    """One refund the agent wants to issue, and the facts of the order."""

    price: float
    opened: bool
    days: int  # since delivery
    amount: float  # what the agent proposed

    @property
    def policy_amount(self) -> float:
        return 0.0 if self.days > WINDOW else round(self.price * (1 - FEE if self.opened else 1), 2)

    @property
    def wrong(self) -> bool:
        return self.amount > self.policy_amount

    @property
    def needs_judgement(self) -> bool:
        """Over the limit, or an exception to the return window: only a person may say yes."""
        return self.amount > LIMIT or self.days > WINDOW


def proposals(n: int = 80, seed: int = 12) -> list[Proposal]:
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        price = rng.choice([12.5, 15.0, 29.99, 39.0, 45.0, 59.0, 68.5, 89.0, 99.0, 179.0, 249.0, 329.0])
        opened, days = rng.random() < 0.4, rng.choice([2, 5, 9, 14, 21, 27, 29, 33, 43])
        p = Proposal(price, opened, days, 0.0)
        forgot_fee = opened and rng.random() < 0.25  # the agent's two mistakes
        ignored_window = days > WINDOW and rng.random() < 0.5
        if days > WINDOW and not ignored_window:
            continue  # the agent correctly refused; no refund was proposed
        p.amount = price if (forgot_fee or ignored_window and not opened) else round(price * (1 - FEE if opened else 1), 2)
        out.append(p)
    return out


def ask_always(p: Proposal) -> str:
    return "ask"


def ask_over_limit(p: Proposal) -> str:
    return "ask" if p.amount > LIMIT else "run"


def check_then_ask(p: Proposal) -> str:
    """Code decides what code can decide. A person sees only what needs judgement."""
    if p.days <= WINDOW and p.amount > p.policy_amount:
        return "refuse"  # the arithmetic is wrong: send it back to the agent, no person needed
    if p.amount > LIMIT or p.days > WINDOW:
        return "ask"
    return "run"


def main() -> None:
    props = proposals()
    print(f"{len(props)} refund proposals: {sum(p.needs_judgement for p in props)} need a person's judgement, "
          f"{sum(p.wrong for p in props)} are more than the policy allows\n")
    print(f"{'gate':<36}{'asks':>5}{'needed a':>10}{'wrong, paid':>13}{'sent back':>11}")
    print(f"{'':<36}{'':>5}{'person':>10}{'unasked':>13}{'by code':>11}")
    for name, gate in [("ask on every refund", ask_always), ("ask over $200", ask_over_limit),
                       ("code checks, then ask on judgement", check_then_ask)]:
        verdicts = [(gate(p), p) for p in props]
        asks = [p for v, p in verdicts if v == "ask"]
        print(f"{name:<36}{len(asks):>5}{sum(p.needs_judgement for p in asks):>10}"
              f"{sum(p.wrong for v, p in verdicts if v == 'run'):>13}{sum(v == 'refuse' for v, _ in verdicts):>11}")


if __name__ == "__main__":
    main()
