"""Exercise 1: pin the returns label code as well as the order numbers.

Run from the code/ folder:  python -m ch07.solutions.ex1_pin_label
"""

from typing import Sequence

from common import Message

from ch07.chat import LABEL_RE, Request, run_chat
from ch07.strategies import PinnedWindow


class PinnedWithLabel(PinnedWindow):
    def __init__(self, budget: int = 600) -> None:
        super().__init__(budget)
        self.name = "pins + label code"

    def build(self, system: str, history: Sequence[Message]) -> Request:
        request = super().build(system, history)
        codes = [c for m in history if m["role"] == "user" for c in LABEL_RE.findall(m["content"])]
        if codes:
            # The newest code wins: a customer who prints a second label means the second one.
            request.system.append(f"- Returns label code the customer gave: {codes[-1]}")
        return request


def main() -> None:
    for strategy in (PinnedWindow(), PinnedWithLabel()):
        run = run_chat(strategy)
        print(f"{run.name:<24} order@25 {run.probe(25)}  order@45 {run.probe(45)}  "
              f"label@58 {run.probe(58)}  order@60 {run.probe(60)}  total in {run.input_tokens:,}")


if __name__ == "__main__":
    main()
