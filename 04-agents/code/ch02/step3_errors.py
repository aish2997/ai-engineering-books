"""Step 3: errors become results, every call gets a result, and the loop
has a step limit.

`_check_args` and `execute` are the final versions (the same code as
agentkit/core.py). `run_agent_v2` is the loop with those two fixes; step 4
adds the record of the run.

Run from the code/ folder:  python -m ch02.step3_errors
"""

from __future__ import annotations

import json
from typing import Any, Sequence

from agentkit import Tool, ToolError
from common import Message, Model, ScriptedModel, ToolCall, ToolSpec, assistant, call, get_model, tool_result, user
from worlds.helpline import HelplineWorld


def _check_args(t: Tool, args: dict[str, Any]) -> str | None:
    """Return a problem with `args`, or None. Only the cheap checks."""
    props = t.input_schema.get("properties", {})
    missing = [p for p in t.input_schema.get("required", []) if p not in args]
    if missing:
        return f"missing required argument(s): {', '.join(missing)}"
    unknown = [a for a in args if a not in props]
    if unknown:
        return f"unknown argument(s): {', '.join(unknown)}; expected {', '.join(props) or 'none'}"
    return None


def execute(tools: dict[str, Tool], tc: ToolCall) -> tuple[str, bool]:
    """Run one tool call. Returns (result text, is_error).

    Nothing a tool does can crash the loop: every failure becomes text the
    model reads on its next turn.
    """
    t = tools.get(tc.name)
    if t is None:
        return f"error: unknown tool {tc.name!r}; available: {', '.join(tools)}", True
    problem = _check_args(t, tc.args)
    if problem:
        return f"error: {problem}", True
    try:
        result = t.fn(**tc.args)
    except ToolError as exc:
        return f"error: {exc}", True
    except Exception as exc:  # a bug or outage in the tool, not the model's fault
        return f"error: {type(exc).__name__}: {exc}", True
    return (result if isinstance(result, str) else json.dumps(result, default=str)), False


def run_agent_v2(
    model: Model, tools: Sequence[Tool], task: str, system: str = "", max_steps: int = 10
) -> tuple[str, str, list[Message]]:
    """Returns (final text, why it stopped, the messages)."""
    by_name = {t.name: t for t in tools}
    specs = [t.spec() for t in tools]
    messages: list[Message] = [user(task)]
    steps = 0
    while True:
        reply = model.chat(messages, system=system, tools=specs)
        messages.append(assistant(reply))
        if not reply.tool_calls:
            return reply.text, "final", messages
        for tc in reply.tool_calls:
            if steps >= max_steps:
                # Every tool call must get a result, even when we stop.
                messages.append(tool_result(tc, "error: step limit reached, call not run", is_error=True))
                continue
            result, is_error = execute(by_name, tc)
            steps += 1
            messages.append(tool_result(tc, result, is_error))
        if steps >= max_steps:
            return "", "max_steps", messages


# --- scripted models with the same three flaws as step 2 ---------------------


def _last_result(messages: Sequence[Message]) -> Message | None:
    return messages[-1] if messages[-1]["role"] == "tool" else None


def _answer(result: Message) -> str:
    order = json.loads(result["content"])
    return f"Order {order['id']} ({order['items'][0]['name']}) has {order['status']} and is on its way to {order['address']}."


def bad_argument(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> object:
    result = _last_result(messages)
    if result is None:
        return call("lookup_order", order_id="1002")  # dropped the "A-" prefix
    if result.get("is_error"):
        return call("lookup_order", order_id="A-1002")  # read the error, fixed the id
    return _answer(result)


def invented_tool(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> object:
    result = _last_result(messages)
    if result is None:
        return call("track_shipment", order_id="A-1002")  # no such tool
    if result.get("is_error"):
        return call("lookup_order", order_id="A-1002")
    return _answer(result)


def never_satisfied(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> object:
    # Two calls per turn, for ever.
    return [call("lookup_order", order_id="A-1002"), call("get_policy", topic="shipping")]


def show(messages: Sequence[Message]) -> None:
    for m in messages[1:]:
        if m["role"] == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
                print(f"    model asks   {tc.id}: {tc.name}({json.dumps(tc.args)})")
        elif m["role"] == "tool":
            flag = "error " if m.get("is_error") else "result"
            print(f"    {flag}       {m['tool_call_id']}: {m['content'][:70]}{'...' if len(m['content']) > 70 else ''}")


def main() -> None:
    world = HelplineWorld()
    tools = world.tools(["lookup_order", "get_policy"])
    task = "Where is my order A-1002?"
    for policy, limit in ((bad_argument, 10), (invented_tool, 10), (never_satisfied, 5)):
        text, stop, messages = run_agent_v2(get_model(ScriptedModel(policy)), tools, task, max_steps=limit)
        print(f"{policy.__name__} (max_steps={limit}):")
        show(messages)
        print(f"    stop: {stop}   final: {text or '(none)'}\n")


if __name__ == "__main__":
    main()
