"""Tool choice: how much freedom the model has to call, or not call, a tool.

Real APIs take a `tool_choice` parameter and enforce it on the server. The
book's shared model interface has no such parameter, so `chat_with_choice`
reproduces each setting with what the interface does have.

Run from the code/ folder:  python -m ch05.tool_choice
"""

from __future__ import annotations

from typing import Sequence

from common import Message, Reply, ToolSpec, user
from common.llm import Model

from .helpline import SYSTEM, helpline_model
from .tools import CANCEL_ORDER, LOOKUP_ORDER, execute

TOOLS = [LOOKUP_ORDER, CANCEL_ORDER]
MUST_CALL = "\nYou must call a tool in this reply. Do not answer in text."


class NoToolCall(Exception):
    pass


def chat_with_choice(
    model: Model,
    messages: Sequence[Message],
    tools: Sequence[ToolSpec],
    tool_choice: str = "auto",
    system: str = SYSTEM,
) -> Reply:
    """`tool_choice` is "auto", "none", "required", or the name of one tool."""
    if tool_choice == "auto":
        return model.chat(messages, system=system, tools=tools)
    if tool_choice == "none":
        return model.chat(messages, system=system, tools=None)
    if tool_choice != "required":
        tools = [t for t in tools if t["name"] == tool_choice]
        if not tools:
            raise ValueError(f"no tool named {tool_choice!r}")
    reply = model.chat(messages, system=system + MUST_CALL, tools=tools)
    if not reply.tool_calls:
        raise NoToolCall(f"tool_choice={tool_choice!r} but the model answered in text")
    return reply


def describe(reply: Reply) -> str:
    if reply.tool_calls:
        return ", ".join(f"{tc.name}({tc.args})" for tc in reply.tool_calls)
    return f'text: "{reply.text}"'


def main() -> None:
    model = helpline_model()
    for question in ["Where is my order A-1002?", "Do you ship to Canada?"]:
        print(question)
        for choice in ["auto", "none", "required", "lookup_order"]:
            reply = chat_with_choice(model, [user(question)], TOOLS, choice)
            print(f"  {choice:<13} {describe(reply)}")
            for tc in reply.tool_calls:
                result = execute(tc)
                if result.get("is_error"):
                    print(f"  {'':<13} -> {result['content']}")
        print()


if __name__ == "__main__":
    main()
