"""Exercise 4: carry a memory note from one conversation into the next.

Run from the code/ folder:  python -m ch07.solutions.ex4_user_memory
"""

from typing import Sequence

from common import Message

from ch07.chat import Request, Turn, helpline_model, load_chat, run_chat
from ch07.strategies import TokenWindow, memory_note_window


class WithUserMemory(TokenWindow):
    """A fresh conversation that starts with what an earlier one learned."""

    def __init__(self, memory: str) -> None:
        super().__init__()
        self.memory = memory
        self.name = "new chat + user memory" if memory else "new chat, no memory"

    def build(self, system: str, history: Sequence[Message]) -> Request:
        request = super().build(system, history)
        if self.memory:
            request.system.append("Notes from this customer's earlier conversations. They may be out of date; "
                                  "check order status with the lookup tool before relying on it.\n" + self.memory)
        return request


def main() -> None:
    # Conversation 1: the 60-turn chat. Fold everything that is left into the note at the end.
    first = memory_note_window()
    run = run_chat(first)
    first.high = 0
    first.build("", run.history + [{"role": "user", "content": "(end of conversation)"}])
    print("Saved for customer cust-204 at the end of conversation 1:")
    print(first.text)

    # Conversation 2, three days later: a new, empty message list.
    turns = [Turn(1, "Hi again. Can you remind me which order my return is under?", probe="order_number", expect="A-4417")]
    for memory in ("", first.text):
        strategy = WithUserMemory(memory)
        again = run_chat(strategy, turns, model=helpline_model(turns))
        print(f"\n{strategy.name}: {again.logs[0].reply}  [{again.probe(1)}]")


if __name__ == "__main__":
    main()
