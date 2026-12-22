"""The same agent loop against the OpenAI Responses API.

This script needs the `openai` package and an API key in OPENAI_API_KEY, and
it calls a real model, so it is not part of the offline examples:

    pip install openai
    python -m ch02.openai_loop
"""

import json
import os

from openai import OpenAI

from agentkit import Tool, execute
from common import ToolCall
from worlds.helpline import SYSTEM_PROMPT, HelplineWorld

MODEL = os.environ.get("OPENAI_MODEL", "gpt-6.2-astra")  # the model in OpenAI's own example
MAX_STEPS = 10


def to_openai(t: Tool) -> dict:
    """agentkit's tool spec, renamed field by field."""
    return {
        "type": "function",
        "name": t.name,
        "description": t.description,
        "parameters": {**t.input_schema, "additionalProperties": False},  # where Anthropic says input_schema
        "strict": True,
    }


def run(task: str) -> str:
    client = OpenAI()
    world = HelplineWorld()
    tools = world.tools(["lookup_order", "get_policy", "issue_refund"])
    by_name = {t.name: t for t in tools}
    input_list: list = [{"role": "user", "content": task}]
    steps = 0
    while True:
        response = client.responses.create(
            model=MODEL,
            instructions=SYSTEM_PROMPT,  # the system prompt
            tools=[to_openai(t) for t in tools],
            input=input_list,
        )
        input_list += response.output  # the model's turn, function calls included
        calls = [item for item in response.output if item.type == "function_call"]
        if not calls:
            return response.output_text
        for item in calls:
            if steps >= MAX_STEPS:
                output = "error: step limit reached, call not run"
            else:
                tc = ToolCall(name=item.name, args=json.loads(item.arguments), id=item.call_id)
                output, _is_error = execute(by_name, tc)
                steps += 1
            input_list.append({"type": "function_call_output", "call_id": item.call_id, "output": output})
        if steps >= MAX_STEPS:
            return "(stopped at the step limit)"


if __name__ == "__main__":
    print(run("I'd like to return the mouse from order A-1001. It's unopened."))
