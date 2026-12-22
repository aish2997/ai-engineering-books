"""Exercise 1: a Conversation class that owns the message list and the bill.

Run from the code/ folder:  python -m ch02.solutions.ex1_conversation
"""

from __future__ import annotations

from typing import Any

from ch02.cost import cost_usd
from ch02.helpline import SYSTEM, helpline_model
from common import Message, assistant, user


class Conversation:
    def __init__(self, model: Any, system: str = "") -> None:
        self.model = model
        self.system = system
        self.messages: list[Message] = []
        self.input_tokens = 0
        self.output_tokens = 0
        self.cost = 0.0

    def send(self, text: str) -> str:
        self.messages.append(user(text))
        reply = self.model.chat(self.messages, system=self.system)
        self.messages.append(assistant(reply))
        self.input_tokens += reply.input_tokens
        self.output_tokens += reply.output_tokens
        self.cost += cost_usd(reply)
        self.last_input_tokens = reply.input_tokens
        return reply.text


def main() -> None:
    chat = Conversation(helpline_model(), system=SYSTEM)
    questions = [
        "How long does standard shipping take?",
        "And express?",
        "Does that include Canada?",
        "What is your return policy?",
        "Is express shipping available for returns?",
        "How long does standard shipping take again?",
    ]
    print(f"{'turn':>4} {'input this turn':>16} {'input so far':>13} {'cost so far':>12}")
    for turn, question in enumerate(questions, start=1):
        chat.send(question)
        print(f"{turn:>4} {chat.last_input_tokens:>16} {chat.input_tokens:>13} {chat.cost:>12.6f}")
    print(f"\nNew text typed by the user: {sum(len(q) for q in questions) // 4} tokens.")
    print(f"Input tokens billed: {chat.input_tokens}, because every turn resends the system prompt and the history.")


if __name__ == "__main__":
    main()
