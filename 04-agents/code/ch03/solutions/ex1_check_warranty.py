"""Exercise 1: a new read tool, `check_warranty`, designed with the chapter's rules.

    python -m ch03.solutions.ex1_check_warranty
"""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import Field

from agentkit import ToolError, execute
from common import call
from worlds.helpline import TODAY, WARRANTY_MONTHS, HelplineWorld

from ch03.tools import Args, OrderId, pydantic_tool


class CheckWarrantyArgs(Args):
    order_id: OrderId
    sku: str = Field(description="SKU of the item, copied from get_order, for example HDP-21.")
    problem: Literal["defect", "accidental_damage"] = Field(
        description="'defect' if the item failed on its own; 'accidental_damage' if it was dropped, spilled on or broken by the customer.")


DESCRIPTION = (
    "Read-only. Say whether one item of an order is covered by the 12-month warranty for the problem the customer "
    "describes. Returns covered true/false, the reason, and what to do next. It does not open a claim: if the item is "
    "covered, call escalate_to_human so a person can arrange the repair or replacement."
)


def make_tool(world: HelplineWorld):
    def check_warranty(a: CheckWarrantyArgs) -> dict[str, Any]:
        order = world.lookup_order(a.order_id)
        item = next((i for i in order["items"] if i["sku"] == a.sku), None)
        if item is None:
            listing = ", ".join(f"{i['sku']} ({i['name']})" for i in order["items"])
            raise ToolError(f"order {a.order_id} has no item with sku {a.sku!r}. Its items are: {listing}.")
        if order["status"] != "delivered":
            raise ToolError(f"order {a.order_id} is {order['status']}; the warranty starts on delivery. If it arrived damaged, call escalate_to_human.")
        delivered = date.fromisoformat(order["delivered_on"])
        months = (TODAY.year - delivered.year) * 12 + TODAY.month - delivered.month - (TODAY.day < delivered.day)
        if a.problem == "accidental_damage":
            return {"covered": False, "reason": "accidental damage is not covered by the warranty", "next_step": "explain the policy; do not escalate"}
        if months >= WARRANTY_MONTHS:
            return {"covered": False, "reason": f"delivered {months} months ago; the warranty lasts {WARRANTY_MONTHS} months", "next_step": "explain the policy"}
        return {"covered": True, "reason": f"defect within {WARRANTY_MONTHS} months of delivery ({delivered.isoformat()})",
                "next_step": "call escalate_to_human with the order id, the sku and the customer's description of the fault"}

    return pydantic_tool("check_warranty", DESCRIPTION, CheckWarrantyArgs, check_warranty)


if __name__ == "__main__":
    tools = {"check_warranty": make_tool(HelplineWorld())}
    for tc in [
        call("check_warranty", order_id="A-1006", sku="HDP-21", problem="defect"),
        call("check_warranty", order_id="A-1006", sku="HDP-21", problem="accidental_damage"),
        call("check_warranty", order_id="A-1006", sku="HDP-21", problem="broken"),
        call("check_warranty", order_id="A-1002", sku="HUB-07", problem="defect"),
    ]:
        print(tc.args["order_id"], tc.args["problem"], "->", execute(tools, tc)[0])
