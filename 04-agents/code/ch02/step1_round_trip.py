"""Step 1: the API is stateless, and one tool round trip done by hand.

Run from the code/ folder:  python -m ch02.step1_round_trip
"""

import json
import re

from common import Message, ScriptedModel, assistant, call, get_model, tool_result, user
from worlds.helpline import HelplineWorld

# What the model is told about the tool: a name, a description, and a JSON
# Schema for the arguments.
LOOKUP_ORDER_SPEC = {
    "name": "lookup_order",
    "description": "Get one order: items, status, delivery date, address and total. Order ids look like A-1234.",
    "input_schema": {
        "type": "object",
        "properties": {"order_id": {"type": "string"}},
        "required": ["order_id"],
    },
}


def scripted(messages: list[Message], system: str, tools: list[dict]) -> object:
    """A stand-in model. Like a real one, it knows only what is in `messages`."""
    said = " ".join(m["content"] for m in messages if m["role"] == "user")
    order_id = re.search(r"A-\d{4}", said)
    results = [m for m in messages if m["role"] == "tool"]
    if results:
        order = json.loads(results[-1]["content"])
        item = order["items"][0]["name"]
        return f"Order {order['id']} ({item}) has {order['status']} and is on its way to {order['address']}. You can follow it under Account > Orders."
    if not order_id:
        return "Which order do you mean? I need an order number; it looks like A-1234."
    if "where" in messages[-1]["content"].lower() and tools:
        return call("lookup_order", order_id=order_id.group(0))
    return f"Thanks. What would you like to know about order {order_id.group(0)}?"


def show(messages: list[Message]) -> None:
    for m in messages:
        line = f"  {m['role']:<9} {m['content']!r}"
        for tc in m.get("tool_calls", []):
            line += f"  tool_calls=[{tc.name}({tc.args}) id={tc.id}]"
        if m["role"] == "tool":
            line = f"  {m['role']:<9} for {m['tool_call_id']}: {m['content'][:60]}..."
        print(line)


def main() -> None:
    model = get_model(ScriptedModel(scripted))
    world = HelplineWorld()

    print("1. Two separate calls. The second knows nothing of the first.")
    first = model.chat([user("My order number is A-1002.")])
    print("  reply 1:", first.text)
    second = model.chat([user("Where is it?")])
    print("  reply 2:", second.text)

    print("\n2. Resend the conversation, and offer a tool.")
    messages = [user("My order number is A-1002."), assistant(first), user("Where is it?")]
    reply = model.chat(messages, tools=[LOOKUP_ORDER_SPEC])
    print(f"  text: {reply.text!r}  stop_reason: {reply.stop_reason}")
    tc = reply.tool_calls[0]
    print(f"  tool call: name={tc.name} args={tc.args} id={tc.id}")

    print("\n3. Run the tool yourself and send the result back.")
    result = world.lookup_order(**tc.args)
    messages.append(assistant(reply))
    messages.append(tool_result(tc, json.dumps(result)))
    final = model.chat(messages, tools=[LOOKUP_ORDER_SPEC])
    messages.append(assistant(final))
    print(f"  text: {final.text}")
    print(f"  stop_reason: {final.stop_reason}")

    print("\n4. The conversation after one round trip:")
    show(messages)
    print(f"\n  input tokens per call: {[first.input_tokens, second.input_tokens, reply.input_tokens, final.input_tokens]}")


if __name__ == "__main__":
    main()
