"""Step 2: tools as Python functions, and the first loop.

`Tool` and `@tool` below are the final versions (the same code as
agentkit/core.py). `run_agent_v1` is the naive loop: it works when
everything goes right and breaks in three ways when it does not.

Run from the code/ folder:  python -m ch02.step2_loop
"""

from __future__ import annotations

import inspect
import json
import types
import typing
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from common import Message, Model, ScriptedModel, ToolSpec, assistant, call, get_model, tool_result, user
from worlds.helpline import HelplineWorld


class ToolError(Exception):
    """Raise inside a tool to send the model an error message it can act on."""


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]
    fn: Callable[..., Any]

    def spec(self) -> ToolSpec:
        """The part of the tool the model sees."""
        return {"name": self.name, "description": self.description, "input_schema": self.input_schema}


_JSON_TYPES: dict[Any, str] = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}


def _json_type(annotation: Any) -> dict[str, Any]:
    origin = typing.get_origin(annotation)
    if origin in (typing.Union, types.UnionType):  # Optional[X] / X | None
        inner = [a for a in typing.get_args(annotation) if a is not type(None)]
        return _json_type(inner[0]) if inner else {}
    if origin is typing.Literal:
        return {"type": "string", "enum": list(typing.get_args(annotation))}
    if origin in (list, dict):
        return {"type": _JSON_TYPES[origin]}
    return {"type": _JSON_TYPES[annotation]} if annotation in _JSON_TYPES else {}


def tool(fn: Callable[..., Any] | None = None, *, name: str | None = None, description: str | None = None) -> Any:
    """Turn a typed function into a `Tool`.

    The tool's name is the function name, its description is the docstring,
    and its input schema comes from the type hints. Parameters with a default
    value are optional.
    """

    def build(f: Callable[..., Any]) -> Tool:
        hints = typing.get_type_hints(f)
        properties: dict[str, Any] = {}
        required: list[str] = []
        for pname, param in inspect.signature(f).parameters.items():
            properties[pname] = _json_type(hints.get(pname, str))
            if param.default is inspect.Parameter.empty:
                required.append(pname)
        schema = {"type": "object", "properties": properties, "required": required}
        return Tool(name or f.__name__, description or inspect.getdoc(f) or "", schema, f)

    return build(fn) if fn is not None else build


def run_agent_v1(model: Model, tools: Sequence[Tool], task: str, system: str = "") -> str:
    """The loop, with nothing to protect it."""
    by_name = {t.name: t for t in tools}
    specs = [t.spec() for t in tools]
    messages: list[Message] = [user(task)]
    while True:
        reply = model.chat(messages, system=system, tools=specs)
        messages.append(assistant(reply))
        if not reply.tool_calls:
            return reply.text
        for tc in reply.tool_calls:
            result = by_name[tc.name].fn(**tc.args)
            messages.append(tool_result(tc, json.dumps(result)))


# --- scripted models: one that behaves and three that do not -----------------


def _answer(messages: Sequence[Message]) -> str:
    order = json.loads([m for m in messages if m["role"] == "tool"][-1]["content"])
    return f"Order {order['id']} ({order['items'][0]['name']}) has {order['status']} and is on its way to {order['address']}."


def well_behaved(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> object:
    if messages[-1]["role"] == "tool":
        return _answer(messages)
    return call("lookup_order", order_id="A-1002")


def bad_argument(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> object:
    return call("lookup_order", order_id="1002")  # dropped the "A-" prefix


def invented_tool(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> object:
    return call("track_shipment", order_id="A-1002")  # no such tool


def never_satisfied(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> object:
    if len(messages) > 100:
        raise RuntimeError("stopped by hand after 50 model calls")
    return call("lookup_order", order_id="A-1002")  # asks again, for ever


def main() -> None:
    world = HelplineWorld()

    @tool
    def lookup_order(order_id: str) -> dict:
        """Get one order: items, status, delivery date, address and total. Order ids look like A-1234."""
        return world.lookup_order(order_id)

    print("spec:", json.dumps(lookup_order.spec(), indent=2))
    task = "Where is my order A-1002?"
    print("\nwell-behaved model:")
    print(" ", run_agent_v1(get_model(ScriptedModel(well_behaved)), [lookup_order], task))
    for policy in (bad_argument, invented_tool, never_satisfied):
        print(f"\n{policy.__name__}:")
        try:
            print(" ", run_agent_v1(ScriptedModel(policy), [lookup_order], task))
        except Exception as exc:
            print(f"  crashed with {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
