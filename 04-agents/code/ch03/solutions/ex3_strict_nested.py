"""Exercise 3: make `to_strict` handle nested models and lists.

    python -m ch03.solutions.ex3_strict_nested
"""

from __future__ import annotations

import copy
import json
from typing import Any, Literal

from pydantic import BaseModel, Field

from ch03.strict import UNSUPPORTED
from ch03.tools import Args, OrderId


class Address(BaseModel):
    street: str = Field(min_length=3)
    city: str
    region: str = Field(description="Two-letter state or province code, for example TX or ON.", min_length=2, max_length=2)
    country: Literal["US", "CA"]
    delivery_note: str | None = None


class ChangeAddressArgs(Args):
    order_id: OrderId
    address: Address


def to_strict(schema: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Apply the strict rules to every object in the schema, including those under $defs."""
    out = copy.deepcopy(schema)
    dropped: list[str] = []

    def walk(node: Any, path: str) -> None:
        if isinstance(node, list):
            for i, child in enumerate(node):
                walk(child, f"{path}[{i}]")
            return
        if not isinstance(node, dict):
            return
        node.pop("title", None)
        node.pop("default", None)
        for key in UNSUPPORTED:
            if key in node:
                dropped.append(f"{path}.{key}={node.pop(key)}")
        if node.get("type") == "object" or "properties" in node:
            node["additionalProperties"] = False
            node["required"] = list(node.get("properties", {}))  # optional fields are already `anyOf [..., null]` in Pydantic's output
        for key, child in node.items():
            if key in ("properties", "$defs"):
                for name, sub in child.items():
                    walk(sub, f"{path}.{name}" if path else name)
            elif key in ("items", "anyOf", "allOf"):
                walk(child, path)

    walk(out, "")
    return out, dropped


if __name__ == "__main__":
    strict, dropped = to_strict(ChangeAddressArgs.model_json_schema())
    print(json.dumps(strict, indent=2))
    print("dropped, still checked by Pydantic:", dropped)
