"""Strict schemas: what the provider can guarantee, and what is still yours to check.

    python -m ch03.strict

Strict mode makes the provider constrain the model's output so that tool
arguments always match the schema. It accepts only a subset of JSON Schema, so
`to_strict` rewrites a Pydantic schema into that subset and reports what it had
to drop. This script prints the tool definitions you would send; it does not
call a provider.
"""

from __future__ import annotations

import copy
import json
from typing import Any

from agentkit import execute
from common import call
from worlds.helpline import HelplineWorld

from ch03.tools import ChangeAddressArgs, FindOrdersArgs, HelplineTools

# Keywords strict mode rejects (Anthropic and OpenAI both publish such a list; check
# the current one). These constraints stay in the Pydantic model and are checked there.
UNSUPPORTED = ("minLength", "maxLength", "minimum", "maximum", "multipleOf")


def to_strict(schema: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Return (strict schema, list of constraints that were dropped)."""
    out = copy.deepcopy(schema)
    dropped: list[str] = []
    out.pop("title", None)
    out["additionalProperties"] = False
    required = set(out.get("required", []))
    for name, prop in out.get("properties", {}).items():
        prop.pop("title", None)
        for key in UNSUPPORTED:
            if key in prop:
                dropped.append(f"{name}.{key}={prop.pop(key)}")
        if name not in required:
            # Strict mode wants every property listed as required. An optional
            # argument becomes "required, but may be null".
            prop.pop("default", None)
            if "enum" in prop:
                prop["enum"] = [*prop["enum"], None]
            prop["type"] = [prop.get("type", "string"), "null"]
    out["required"] = list(out.get("properties", {}))
    return out, dropped


def anthropic_tool(name: str, description: str, schema: dict[str, Any]) -> dict[str, Any]:
    return {"name": name, "description": description, "strict": True, "input_schema": schema}


def openai_tool(name: str, description: str, schema: dict[str, Any]) -> dict[str, Any]:
    return {"type": "function", "name": name, "description": description, "strict": True, "parameters": schema}


def main() -> None:
    schema, dropped = to_strict(ChangeAddressArgs.model_json_schema())
    print("change_address, strict, in Anthropic's shape:")
    print(json.dumps(anthropic_tool("change_address", "WRITES: replaces the delivery address...", schema), indent=2))
    print(f"dropped, still checked by Pydantic: {dropped}\n")

    schema, _ = to_strict(FindOrdersArgs.model_json_schema())
    print("find_orders, strict, in OpenAI's shape (note the optional `status`):")
    print(json.dumps(openai_tool("find_orders", "Read-only. List a customer's orders...", schema), indent=2))

    print("\nWhat strict mode would prevent, and what it cannot:")
    tools = {t.name: t for t in HelplineTools(HelplineWorld()).tools()}
    cases = [
        ("wrong enum value", call("refund_item", order_id="A-1003", sku="SPK-12", reason="opened")),
        ("extra argument", call("get_order", order_id="A-1003", include_history=True)),
        ("missing argument", call("refund_item", order_id="A-1003", sku="SPK-12")),
        ("valid shape, wrong item", call("refund_item", order_id="A-1003", sku="SPK-21", reason="changed_mind")),
        ("valid shape, too short", call("change_address", order_id="A-1004", address="Denver")),
    ]
    for label, tc in cases:
        result, is_error = execute(tools, tc)
        print(f"  {label:<24} -> {result[:118]}")


if __name__ == "__main__":
    main()
