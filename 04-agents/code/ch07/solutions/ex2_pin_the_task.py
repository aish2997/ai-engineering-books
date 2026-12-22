"""Exercise 2: compaction that never summarises the user's task.

The first user message is kept word for word; only what follows it is
summarised. Even the short-paragraph summary is then safe for the rule.

Run from the code/ folder:  python -m ch07.solutions.ex2_pin_the_task
"""

from __future__ import annotations

from common import Message, get_model

from ..buildr import CONSTRAINT, TASK, BuildrWorld, buildr_model
from ..context import NAIVE_INSTRUCTIONS, Compactor, scripted_summariser
from ..loop import run_with_context


class PinnedCompactor(Compactor):
    def __call__(self, messages: list[Message]) -> list[Message]:
        task, rest = messages[0], messages[1:]
        compacted = super().__call__(rest)
        return [task, *compacted]


def main() -> None:
    for cls in (Compactor, PinnedCompactor):
        with BuildrWorld(lean=True) as world:
            compact = cls(get_model(scripted_summariser()), NAIVE_INSTRUCTIONS, trigger_tokens=3_500, keep_recent=6)
            out = run_with_context(get_model(buildr_model()), world.tools(), TASK, system=world.system_prompt(), compact=compact)
            in_last_request = any(CONSTRAINT in block for block in out.calls[-1].blocks)
            print(f"{cls.__name__:<16} compactions: {compact.compactions}  rule still in the request: {str(in_last_request):<5}  "
                  f"finance rule: {'BROKEN' if world.uses_float_for_money() else 'kept'}  largest request: {out.peak:,}")
    print("\nCost: the task is re-sent on every call (80 tokens here). Limit: it protects only rules given in the first message.")


if __name__ == "__main__":
    main()
