"""Exercise 3: ask the customer to confirm before a tool that changes something runs.

Run from the code/ folder:  python -m ch05.solutions.ex3_confirm_cancel
"""

from __future__ import annotations

from typing import Callable

from common import Message, assistant, tool_result, user
from common.llm import Model

from ..helpline import SYSTEM, helpline_model, show
from ..loop import TOOLS, StepLimitReached
from ..orders import ORDERS, reset_orders
from ..tools import execute

NEEDS_CONFIRMATION = {"cancel_order"}


def run_turn_with_confirmation(
    model: Model,
    messages: list[Message],
    confirm: Callable[[str], bool],
    max_steps: int = 5,
) -> None:
    for _ in range(max_steps):
        reply = model.chat(messages, system=SYSTEM, tools=TOOLS)
        messages.append(assistant(reply))
        if not reply.tool_calls:
            return
        for tc in reply.tool_calls:
            if tc.name in NEEDS_CONFIRMATION and not confirm(f"{tc.name} {tc.args}"):
                # A refusal is a result too: the model must be told the call did not run.
                messages.append(tool_result(tc, "The customer declined. The order was not cancelled.", is_error=True))
            else:
                messages.append(execute(tc))
    raise StepLimitReached


def main() -> None:
    for answer in (True, False):
        reset_orders()
        print(f"--- customer clicks {'Confirm' if answer else 'Keep my order'}")
        messages = [user("Please cancel my order A-1004.")]
        run_turn_with_confirmation(helpline_model(), messages, confirm=lambda prompt: answer)
        for m in messages[1:]:
            show(m)
        print(f"order status in the database: {ORDERS['A-1004']['status']}")
    reset_orders()


if __name__ == "__main__":
    main()
