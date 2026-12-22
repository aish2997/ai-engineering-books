"""Short-term memory is the message list. Lose the list and the agent knows nothing.

Run from the code/ folder:  python -m ch06.run_forgets
"""

from typing import Any

from common import Model, Reply, ScriptedModel, get_model
from worlds.helpline import HelplineWorld

from .helpline_memory import turn
from .scripted import support_policy

OMAR = "omar@example.com"


class Recorder:
    """Wraps a model and notes how much each call was sent."""

    def __init__(self, model: Model) -> None:
        self.model, self.sizes = model, []

    def chat(self, messages: Any, **kwargs: Any) -> Reply:
        reply = self.model.chat(messages, **kwargs)
        self.sizes.append((len(messages), reply.input_tokens))
        return reply


def main() -> None:
    world = HelplineWorld()
    model = Recorder(get_model(ScriptedModel(support_policy)))

    print("session 1")
    first = turn(model, world, None, OMAR, "s1", "2026-11-02",
                 "Hi, it's Omar. The Bluetooth speaker from order A-1003 crackles at high volume and I'd like to return it. I have opened it.")
    print(f"  agent: {first.final}")
    second = turn(model, world, None, OMAR, "s1", "2026-11-02", "And when will the money arrive?", history=first.messages)
    print("  customer: And when will the money arrive?")
    print(f"  agent: {second.final}")
    print(f"  messages sent on each model call: {[n for n, _ in model.sizes]}")
    print(f"  input tokens on each model call:  {[t for _, t in model.sizes]}")

    print("\nsession 2, three days later, a new message list")
    later = turn(model, world, None, OMAR, "s2", "2026-11-05", "Hi, it's Omar. Has the refund for my speaker gone through?")
    print(f"  agent: {later.final}")
    print(f"  messages sent: {model.sizes[-1][0]}")


if __name__ == "__main__":
    main()
