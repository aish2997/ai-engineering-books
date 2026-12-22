"""One tool-use round trip against the Anthropic Messages API, by hand.

This script needs the `anthropic` package and credentials, and it calls a
real model, so it is not part of the offline examples:

    pip install anthropic
    python -m ch01.anthropic_round_trip
"""

import json

import anthropic

from worlds.helpline import HelplineWorld

world = HelplineWorld()
client = anthropic.Anthropic()  # reads credentials from the environment

request = {
    "model": "claude-opus-5-5",
    "max_tokens": 16000,
    "system": "You are Helpline, the support agent for an online electronics shop. Look up an order before you state facts about it.",
    "tools": [
        {
            "name": "lookup_order",
            "description": "Get one order: items, status, delivery date, address and total. Order ids look like A-1234.",
            "input_schema": {
                "type": "object",
                "properties": {"order_id": {"type": "string", "description": "The order id, for example A-1234"}},
                "required": ["order_id"],
            },
        }
    ],
    # If the model declines a request for safety reasons, re-run it on another model.
    "betas": ["server-side-fallback-2026-07-01"],
    "fallbacks": "default",
}
messages = [{"role": "user", "content": "Where is my order A-1002?"}]

# Request 1: the model reads the question and the tool list.
response = client.beta.messages.create(**request, messages=messages)
print("stop_reason:", response.stop_reason)
for block in response.content:
    print("block:", block.type)

if response.stop_reason != "tool_use":  # it answered, declined or ran out of tokens
    print("".join(b.text for b in response.content if b.type == "text"))
    raise SystemExit

# Your code runs the tool. The model never touches the order system.
tool_use = next(b for b in response.content if b.type == "tool_use")
print("the model asks for:", tool_use.name, tool_use.input)
result = world.lookup_order(**tool_use.input)

# Request 2: everything so far, plus the result, keyed to the tool_use id.
messages.append({"role": "assistant", "content": response.content})
messages.append(
    {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": tool_use.id, "content": json.dumps(result)}],
    }
)
followup = client.beta.messages.create(**request, messages=messages)
print("stop_reason:", followup.stop_reason)
print("".join(b.text for b in followup.content if b.type == "text"))
print("tokens in/out:", followup.usage.input_tokens, followup.usage.output_tokens)
