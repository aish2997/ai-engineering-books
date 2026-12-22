"""Step 4, the finished loop: Helpline answers "where is my order", then the
same conversation continues with a return.

Uses agentkit/core.py, the file this chapter builds.

Run from the code/ folder:  python -m ch02.helpline_case
"""

import json
from typing import Sequence

from agentkit import print_run, run_agent
from common import Message, ScriptedModel, ToolSpec, call, get_model
from worlds.helpline import SYSTEM_PROMPT, HelplineWorld


def scripted(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> object:
    """Helpline, scripted. It reads the latest user message and the tool
    results that came after it, and picks the next step."""
    last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
    ask = messages[last_user]["content"].lower()
    results = [m for m in messages[last_user + 1 :] if m["role"] == "tool"]
    if "where is" in ask:
        if not results:
            return call("lookup_order", order_id="A-1002")
        order = json.loads(results[0]["content"])
        return f"Order A-1002 (USB-C hub) has {order['status']} and is on its way to {order['address']}. Standard shipping takes 3-5 business days. You can follow it under Account > Orders."
    if "return" in ask:
        if not results:
            # Two independent lookups, asked for in one turn.
            return [call("lookup_order", order_id="A-1001"), call("get_policy", topic="returns")]
        if len(results) == 2:
            order = json.loads(results[0]["content"])
            item = order["items"][0]
            return call("issue_refund", order_id="A-1001", amount=item["price"], reason="unopened return within 30 days")
        return "Done. I've refunded $29.99 for the wireless mouse, in full because it is unopened. The refund will arrive within 5 business days."
    return "I can help with orders, returns, shipping and warranties. What do you need?"


def main() -> None:
    world = HelplineWorld()
    model = get_model(ScriptedModel(scripted))
    tools = world.tools()

    first = run_agent(model, tools, "Hi, where is my order A-1002?", system=SYSTEM_PROMPT)
    print_run(first, width=110)

    print()
    second = run_agent(
        model,
        tools,
        "Thanks. I'd also like to return the mouse from order A-1001. It's unopened.",
        system=SYSTEM_PROMPT,
        messages=first.messages,  # continue the same conversation
        on_step=lambda step: print(f"  [live] step {step.index}: {step.call.name}"),
    )
    print_run(second, width=110)

    print()
    print("roles in the conversation:", " ".join(m["role"] for m in second.messages))
    print("refunds in the world:     ", world.refunds)


if __name__ == "__main__":
    main()
