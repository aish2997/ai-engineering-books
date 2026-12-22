"""Exercise 1: add a tool with an enum argument and a number argument.

Run from the code/ folder:  python -m ch05.solutions.ex1_shipping_quote
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from common import ScriptedModel, ToolSpec, call, get_model, user

from ..helpline import show
from ..loop import run_turn
from ..tools import REGISTRY, Tool

SHIPPING_QUOTE: ToolSpec = {
    "name": "shipping_quote",
    "description": (
        "Return the shipping cost and delivery time for an order total and a shipping "
        "method. Use this for any question about what shipping will cost."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "order_total_usd": {"type": "number", "minimum": 0, "description": "Order total before shipping."},
            "method": {"type": "string", "enum": ["standard", "express"]},
        },
        "required": ["order_total_usd", "method"],
        "additionalProperties": False,
    },
}


class QuoteArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_total_usd: float = Field(ge=0)
    method: Literal["standard", "express"]


def shipping_quote(order_total_usd: float, method: str) -> dict:
    if method == "express":
        return {"method": method, "cost_usd": 14.99, "business_days": "1-2"}
    cost = 0.0 if order_total_usd > 50 else 4.99
    return {"method": method, "cost_usd": cost, "business_days": "3-5"}


registry = {**REGISTRY, "shipping_quote": Tool(SHIPPING_QUOTE, QuoteArgs, shipping_quote)}


def main() -> None:
    # The scripted model first uses a method the enum does not allow, then corrects itself.
    model = get_model(
        ScriptedModel.replay(
            [
                call("shipping_quote", order_total_usd=45, method="overnight"),
                call("shipping_quote", order_total_usd=45, method="express"),
                "Express shipping on a $45.00 order costs $14.99 and takes 1-2 business days.",
            ]
        )
    )
    messages = [user("How much is the fastest shipping on a $45 order?")]
    # `registry` is passed through run_turn to execute().
    run_turn(model, messages, tools=[SHIPPING_QUOTE], registry=registry)
    for m in messages:
        show(m)


if __name__ == "__main__":
    main()
