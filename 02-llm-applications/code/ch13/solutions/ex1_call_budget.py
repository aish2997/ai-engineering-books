"""Exercise 1: a per-request call budget in the thin wrapper.

Run from code/:  python -m ch13.solutions.ex1_call_budget
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from ch13 import plain_version
from ch13.scripted import BAD_RECORD, QUESTION, REPLIES, TRANSCRIPT
from ch13.thin import Client
from common.llm import Message, Reply, ScriptedModel


class CallBudgetExceeded(RuntimeError):
    pass


@dataclass
class BudgetedClient(Client):
    max_calls: int = 3

    def call(self, purpose: str, messages: Sequence[Message], system: str = "", max_tokens: int = 4000) -> Reply:
        if len(self.records) >= self.max_calls:
            raise CallBudgetExceeded(f"'{purpose}' would be call {len(self.records) + 1}; the budget is {self.max_calls}")
        return super().call(purpose, messages, system=system, max_tokens=max_tokens)


def run(replies: list[str], budget: int) -> None:
    client = BudgetedClient(ScriptedModel.replay(replies), max_calls=budget)
    try:
        plain_version.extract(client, TRANSCRIPT)
        plain_version.answer(client, TRANSCRIPT, QUESTION)
        print(f"finished within budget: {client.usage()}\n")
    except CallBudgetExceeded as error:
        print(f"stopped: {error}\n")


if __name__ == "__main__":
    run(REPLIES, budget=3)
    run(REPLIES, budget=2)
    # A caller that raised MAX_ATTEMPTS without thinking about cost is caught too.
    plain_version.MAX_ATTEMPTS = 6
    run([BAD_RECORD] * 6, budget=4)
