"""Tool definitions for Helpline, and the code that runs a tool call safely."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from common import Message, ToolCall, ToolSpec, tool_result

from .orders import OrderError, cancel_order, lookup_order

# --- what the model sees ------------------------------------------------------

ORDER_ID_SCHEMA = {
    "type": "string",
    "pattern": "^A-[0-9]{4}$",
    "description": "The order id exactly as the customer gave it, for example A-1234.",
}

LOOKUP_ORDER: ToolSpec = {
    "name": "lookup_order",
    "description": (
        "Look up one order by its id and return its item, total, status and dates. "
        "Use this whenever the customer asks where an order is, whether it has "
        "shipped, or when it will arrive. Do not guess an order id: if the customer "
        "has not given one, ask for it."
    ),
    "input_schema": {
        "type": "object",
        "properties": {"order_id": ORDER_ID_SCHEMA},
        "required": ["order_id"],
        "additionalProperties": False,
    },
}

CANCEL_ORDER: ToolSpec = {
    "name": "cancel_order",
    "description": (
        "Cancel one order and refund it. Only works while the order's status is "
        "'processing'. Call this only when the customer has clearly asked to cancel."
    ),
    "input_schema": {
        "type": "object",
        "properties": {"order_id": ORDER_ID_SCHEMA},
        "required": ["order_id"],
        "additionalProperties": False,
    },
}

# --- what your code checks ----------------------------------------------------


class OrderArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_id: str = Field(pattern=r"^A-[0-9]{4}$")


@dataclass
class Tool:
    spec: ToolSpec
    args: type[BaseModel]
    run: Callable[..., dict]


REGISTRY: dict[str, Tool] = {
    "lookup_order": Tool(LOOKUP_ORDER, OrderArgs, lookup_order),
    "cancel_order": Tool(CANCEL_ORDER, OrderArgs, cancel_order),
}


def _describe(error: ValidationError) -> str:
    parts = []
    for e in error.errors():
        field = ".".join(str(p) for p in e["loc"]) or "arguments"
        parts.append(f"{field}: {e['msg']}")
    return "Invalid arguments. " + "; ".join(parts)


def execute(call: ToolCall, registry: dict[str, Tool] = REGISTRY, **context: object) -> Message:
    """Run one tool call and return the tool-result message for it.

    Never raises: every failure becomes a result the model can read.
    `context` holds values that come from your application, not from the
    model (the logged-in customer's id, for example).
    """
    tool = registry.get(call.name)
    if tool is None:
        return tool_result(call, f"Unknown tool '{call.name}'.", is_error=True)
    try:
        args = tool.args.model_validate(call.args)
    except ValidationError as error:
        return tool_result(call, _describe(error), is_error=True)
    try:
        result = tool.run(**args.model_dump(), **context)
    except OrderError as error:
        return tool_result(call, str(error), is_error=True)
    except Exception:
        # Details go to your logs, not to the model or the customer.
        return tool_result(call, "The order system is unavailable. Try again later.", is_error=True)
    return tool_result(call, json.dumps(result))
