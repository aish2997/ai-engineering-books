"""The chapter's round trip with OpenAI function calling on the Responses API.

Written from the documentation (checked 1 December 2026):
https://developers.openai.com/api/docs/guides/function-calling
NOT executed for the book: it needs `pip install openai` and an OPENAI_API_KEY
in the environment. The model name is the one the guide's examples used on
that date; replace it with a current one.
"""

from __future__ import annotations

import json

from openai import OpenAI

from .helpline import SYSTEM
from .tools import execute
from common import ToolCall

MODEL = "gpt-6.2-astra"

tools = [
    {
        "type": "function",
        "name": "lookup_order",
        "description": (
            "Look up one order by its id and return its item, total, status and dates. "
            "Use this whenever the customer asks where an order is."
        ),
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "The order id exactly as the customer gave it, for example A-1234.",
                },
            },
            "required": ["order_id"],
            "additionalProperties": False,
        },
    },
]


def main() -> None:
    client = OpenAI()
    input_list: list = [{"role": "user", "content": "Where is my order A-1001?"}]

    response = client.responses.create(model=MODEL, instructions=SYSTEM, tools=tools, input=input_list)

    # Keep everything the model produced; the function_call items must be sent back.
    input_list += response.output

    for item in response.output:
        if item.type == "function_call":
            # `arguments` is a JSON string. Our own validation and execution take over here.
            call = ToolCall(name=item.name, args=json.loads(item.arguments), id=item.call_id)
            result = execute(call, customer_id="C-501")
            input_list.append({"type": "function_call_output", "call_id": item.call_id, "output": result["content"]})

    response = client.responses.create(model=MODEL, instructions=SYSTEM, tools=tools, input=input_list)
    print(response.output_text)


if __name__ == "__main__":
    main()
