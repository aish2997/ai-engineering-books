"""A minimal tool loop: call the model, run what it asks for, repeat.

Run from the code/ folder:  python -m ch05.loop
"""

from __future__ import annotations

from typing import Sequence

from common import Message, Reply, ScriptedModel, ToolSpec, assistant, call, user
from common.llm import Model

from .helpline import SYSTEM, helpline_model, show
from .orders import reset_orders
from .tools import CANCEL_ORDER, LOOKUP_ORDER, execute

TOOLS = [LOOKUP_ORDER, CANCEL_ORDER]


class StepLimitReached(Exception):
    """The model kept asking for tools and never answered."""


def run_turn(
    model: Model,
    messages: list[Message],
    tools: Sequence[ToolSpec] = TOOLS,
    system: str = SYSTEM,
    max_steps: int = 5,
    **context: object,
) -> Reply:
    """Answer the latest user message, running tools as the model asks for them.

    Appends every assistant message and tool result to `messages`.
    """
    for _ in range(max_steps):
        reply = model.chat(messages, system=system, tools=tools)
        messages.append(assistant(reply))
        if not reply.tool_calls:
            return reply
        for tool_call in reply.tool_calls:
            messages.append(execute(tool_call, **context))
    raise StepLimitReached(f"no final answer after {max_steps} model calls")


def demo(title: str, question: str, model: Model, **kwargs: object) -> None:
    reset_orders()
    print(f"--- {title}")
    messages = [user(question)]
    try:
        run_turn(model, messages, **kwargs)
    except StepLimitReached as error:
        for m in messages:
            show(m)
        print(f"stopped      {error}; handing the chat to a human agent")
        return
    for m in messages:
        show(m)
    print(f"model calls: {sum(m['role'] == 'assistant' for m in messages)}")


def main() -> None:
    demo("cancel an order that is still processing", "Please cancel my order A-1004.", helpline_model())
    print()
    demo("cancel an order that has shipped", "Please cancel my order A-1002.", helpline_model())
    print()
    # A model that never stops asking. The step limit is what ends the turn.
    stuck = ScriptedModel(lambda messages, system, tools: call("lookup_order", order_id="A-1009"))
    demo("a model that never stops asking", "Where is my order A-1009?", stuck, max_steps=3)


if __name__ == "__main__":
    main()
