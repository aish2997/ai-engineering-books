"""Exercise 2: a model that calls a tool you never defined.

Run from the code/ folder:  python -m ch05.solutions.ex2_unknown_tool
"""

from __future__ import annotations

from common import Message, ScriptedModel, ToolCall, assistant, call, get_model, tool_result, user

from ..helpline import show
from ..tools import LOOKUP_ORDER, REGISTRY, Tool, execute


def execute_with_hint(tool_call: ToolCall, registry: dict[str, Tool] = REGISTRY, **context: object) -> Message:
    """Like execute(), but an unknown tool name gets a result that lists the real ones."""
    if tool_call.name not in registry:
        names = ", ".join(sorted(registry))
        return tool_result(tool_call, f"Unknown tool '{tool_call.name}'. Available tools: {names}.", is_error=True)
    return execute(tool_call, registry, **context)


def main() -> None:
    model = get_model(
        ScriptedModel.replay(
            [
                call("track_package", order_id="A-1002"),  # not a tool we offer
                call("lookup_order", order_id="A-1002"),
                "Order A-1002 (USB-C hub) has shipped and should arrive between 2 and 4 December 2026.",
            ]
        )
    )
    messages = [user("Can you track my package for order A-1002?")]
    # Same loop as the chapter, written out so the executor can be swapped.
    for _ in range(5):
        reply = model.chat(messages, tools=[LOOKUP_ORDER])
        messages.append(assistant(reply))
        if not reply.tool_calls:
            break
        messages.extend(execute_with_hint(tc) for tc in reply.tool_calls)
    for m in messages:
        show(m)


if __name__ == "__main__":
    main()
