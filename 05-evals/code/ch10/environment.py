"""The test environment: a fake order database and the tools that act on it.

Every trial starts from the same known state (data/orders.json), and every
tool call changes only this in-memory copy. The grader reads the database
afterwards, so it sees what happened and not what the agent said happened.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

DATA = Path(__file__).parent / "data"
ORDER_ID = re.compile(r"^A-\d{4}$")

REFUND_LIMIT = 200.00  # refunds above this must be escalated to a person
RETURN_WINDOW_DAYS = 30

# name -> description and parameter types. The agent sees this in its prompt
# and the argument-validity scorer checks calls against it.
TOOL_SPECS: dict[str, dict[str, Any]] = {
    "lookup_order": {"description": "Get an order's items, status and address.", "params": {"order_id": str}},
    "issue_refund": {"description": "Refund an amount in dollars to the customer.", "params": {"order_id": str, "amount": float}},
    "escalate_to_human": {"description": "Hand the case to a human agent.", "params": {"order_id": str, "reason": str}},
    "cancel_order": {"description": "Cancel an order that has not shipped.", "params": {"order_id": str}},
    "update_address": {"description": "Change the delivery address of an order that has not shipped.", "params": {"order_id": str, "address": str}},
}


def order_total(order: dict) -> float:
    return round(sum(item["price"] for item in order["items"]), 2)


class OrderDB:
    def __init__(self, state: dict | None = None) -> None:
        state = state or json.loads((DATA / "orders.json").read_text())
        self.orders: dict[str, dict] = {o["id"]: copy.deepcopy(o) for o in state["orders"]}
        self.refunds: list[dict] = copy.deepcopy(state["refunds"])
        self.escalations: list[dict] = copy.deepcopy(state["escalations"])

    def snapshot(self) -> dict:
        """The parts of the state a grader compares, in a stable order."""
        return {
            "status": {i: o["status"] for i, o in sorted(self.orders.items())},
            "address": {i: o["address"] for i, o in sorted(self.orders.items())},
            "refunds": sorted([r["order_id"], r["amount"]] for r in self.refunds),
            "escalations": sorted(e["order_id"] for e in self.escalations),
        }


class Toolbox:
    """Runs tool calls against one database. `faults` makes a tool fail its first N calls."""

    def __init__(self, db: OrderDB, faults: dict[str, int] | None = None) -> None:
        self.db = db
        self.faults = dict(faults or {})

    def call(self, tool: str, args: dict) -> dict:
        if tool not in TOOL_SPECS:
            return {"error": f"unknown tool {tool!r}"}
        if self.faults.get(tool, 0) > 0:
            self.faults[tool] -= 1
            return {"error": "payment service timed out, please retry"}
        try:
            return getattr(self, f"_{tool}")(**args)
        except TypeError as exc:
            return {"error": f"bad arguments: {exc}"}

    def _order(self, order_id: str) -> dict | None:
        if not isinstance(order_id, str) or not ORDER_ID.match(order_id):
            return None
        return self.db.orders.get(order_id)

    def _lookup_order(self, order_id: str) -> dict:
        order = self._order(order_id)
        if order is None:
            return {"error": f"no order {order_id!r}; ids look like A-1234"}
        return {**order, "total": order_total(order)}

    def _issue_refund(self, order_id: str, amount: float) -> dict:
        order = self._order(order_id)
        if order is None:
            return {"error": f"no order {order_id!r}; ids look like A-1234"}
        if not 0 < amount <= order_total(order):
            return {"error": f"amount must be between 0 and the order total {order_total(order)}"}
        # The tool does not enforce the refund limit or the return window.
        # That is policy the agent was told to follow, and the eval checks it.
        self.db.refunds.append({"order_id": order_id, "amount": round(amount, 2)})
        order["status"] = "refunded"
        return {"ok": True, "refunded": round(amount, 2)}

    def _escalate_to_human(self, order_id: str, reason: str) -> dict:
        self.db.escalations.append({"order_id": order_id, "reason": reason})
        return {"ok": True, "ticket": f"ESC-{len(self.db.escalations):03d}"}

    def _cancel_order(self, order_id: str) -> dict:
        order = self._order(order_id)
        if order is None:
            return {"error": f"no order {order_id!r}; ids look like A-1234"}
        if order["status"] != "processing":
            return {"error": f"order is {order['status']} and cannot be cancelled"}
        order["status"] = "cancelled"
        return {"ok": True}

    def _update_address(self, order_id: str, address: str) -> dict:
        order = self._order(order_id)
        if order is None:
            return {"error": f"no order {order_id!r}; ids look like A-1234"}
        if order["status"] != "processing":
            return {"error": f"order is {order['status']}; the address can no longer change"}
        order["address"] = address
        return {"ok": True}
