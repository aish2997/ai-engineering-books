"""One tool round trip, written out step by step.

Run from the code/ folder:  python -m ch05.round_trip
"""

from __future__ import annotations

import json

from common import assistant, tool_result, user

from .helpline import SYSTEM, helpline_model
from .orders import lookup_order
from .tools import LOOKUP_ORDER


def main() -> None:
    model = helpline_model()
    tools = [LOOKUP_ORDER]

    # 1. Send the question together with the tool definitions.
    messages = [user("Where is my order A-1001?")]
    first = model.chat(messages, system=SYSTEM, tools=tools)
    print("1. request: 1 message, 1 tool definition")

    # 2. The model replies with a tool call instead of an answer.
    tool_call = first.tool_calls[0]
    print(f"2. reply:   stop_reason={first.stop_reason!r} text={first.text!r}")
    print(f"            tool call id={tool_call.id!r} name={tool_call.name!r} args={tool_call.args}")

    # 3. Your code runs the function. The model never touches the database.
    order = lookup_order(**tool_call.args)
    print(f"3. ran:     lookup_order -> {json.dumps(order)}")

    # 4. Send everything back: the question, the model's tool call, the result.
    messages.append(assistant(first))
    messages.append(tool_result(tool_call, json.dumps(order)))
    second = model.chat(messages, system=SYSTEM, tools=tools)
    print(f"4. request: {len(messages)} messages (user, assistant tool call, tool result)")

    # 5. Now the model answers in words.
    print(f"5. reply:   stop_reason={second.stop_reason!r}")
    print(f"            {second.text}")
    print(f"tokens in/out: call 1 {first.input_tokens}/{first.output_tokens}, "
          f"call 2 {second.input_tokens}/{second.output_tokens}")


if __name__ == "__main__":
    main()
