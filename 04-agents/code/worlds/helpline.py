"""Helpline's world: a fake order system and the tools an agent uses on it.

Helpline is the support agent for an online electronics shop. Chapters that
use Helpline share this file so that orders, prices and policy are the same
everywhere in the book.

Every `HelplineWorld()` starts from the same state, and tools change only
that in-memory copy, so runs are repeatable and tests can inspect what the
agent actually did (`world.refunds`, `world.snapshot()`), not what it said.
"""

from __future__ import annotations

import copy
import re
from datetime import date
from typing import Any

from agentkit import Tool, ToolError, tool

TODAY = date(2026, 11, 2)  # fixed so that "days since delivery" never changes

# --- policy: the same facts in every chapter --------------------------------
RETURN_WINDOW_DAYS = 30  # returns accepted within 30 days of delivery
RESTOCKING_FEE = 0.15  # 15% deducted when the item has been opened
REFUND_LIMIT = 200.00  # refunds above this need a human's approval
REFUND_DAYS = 5  # business days for a refund to arrive
WARRANTY_MONTHS = 12  # accidental damage is not covered

POLICY: dict[str, str] = {
    "returns": "Items can be returned within 30 days of delivery. Opened items have a 15% restocking fee. Unopened items are refunded in full.",
    "refunds": "Refunds go to the original payment method and arrive within 5 business days. Refunds over $200 must be approved by a human agent.",
    "shipping": "Standard shipping takes 3-5 business days and costs $4.99, free on orders over $50. Express shipping takes 1-2 business days and costs $14.99. We ship to the US and Canada only.",
    "warranty": "Products have a 12-month warranty against defects. Accidental damage is not covered.",
    "orders": "Orders can be cancelled or have their address changed only while their status is 'processing'. Customers see order status under Account > Orders.",
}

ORDERS: list[dict[str, Any]] = [
    {"id": "A-1001", "customer": "maya@example.com", "status": "delivered", "delivered_on": "2026-10-28", "address": "8 Kings Road, Austin, TX",
     "items": [{"sku": "MOU-01", "name": "Wireless mouse", "price": 29.99, "opened": False}]},
    {"id": "A-1002", "customer": "maya@example.com", "status": "shipped", "delivered_on": None, "address": "8 Kings Road, Austin, TX",
     "items": [{"sku": "HUB-07", "name": "USB-C hub", "price": 45.00, "opened": False}]},
    {"id": "A-1003", "customer": "omar@example.com", "status": "delivered", "delivered_on": "2026-10-23", "address": "2 Church Lane, Columbus, OH",
     "items": [{"sku": "SPK-12", "name": "Bluetooth speaker", "price": 68.50, "opened": True}]},
    {"id": "A-1004", "customer": "lin@example.com", "status": "processing", "delivered_on": None, "address": "31 Park View, Denver, CO",
     "items": [{"sku": "KBD-03", "name": "Mechanical keyboard", "price": 89.00, "opened": False}]},
    {"id": "A-1005", "customer": "omar@example.com", "status": "delivered", "delivered_on": "2026-10-26", "address": "2 Church Lane, Columbus, OH",
     "items": [{"sku": "KBD-03", "name": "Mechanical keyboard", "price": 89.00, "opened": False},
               {"sku": "PAD-02", "name": "Mouse pad", "price": 15.00, "opened": False},
               {"sku": "CBL-09", "name": "HDMI cable", "price": 12.50, "opened": True}]},
    {"id": "A-1006", "customer": "sofia@example.com", "status": "delivered", "delivered_on": "2026-09-20", "address": "77 Station Road, Tacoma, WA",
     "items": [{"sku": "HDP-21", "name": "Noise-cancelling headphones", "price": 179.00, "opened": True}]},
    {"id": "A-1007", "customer": "sofia@example.com", "status": "delivered", "delivered_on": "2026-10-30", "address": "77 Station Road, Tacoma, WA",
     "items": [{"sku": "MON-27", "name": "27-inch monitor", "price": 329.00, "opened": False}]},
    {"id": "A-1008", "customer": "lin@example.com", "status": "delivered", "delivered_on": "2026-10-19", "address": "31 Park View, Denver, CO",
     "items": [{"sku": "CAM-05", "name": "Webcam", "price": 59.00, "opened": True},
               {"sku": "MIC-11", "name": "USB microphone", "price": 99.00, "opened": False}]},
    {"id": "A-1009", "customer": "david@example.com", "status": "processing", "delivered_on": None, "address": "14 Elm Street, Toronto, ON",
     "items": [{"sku": "TAB-10", "name": "10-inch tablet", "price": 249.00, "opened": False}]},
    {"id": "A-1010", "customer": "david@example.com", "status": "cancelled", "delivered_on": None, "address": "14 Elm Street, Toronto, ON",
     "items": [{"sku": "CHG-04", "name": "65W charger", "price": 39.00, "opened": False}]},
]

_ORDER_ID = re.compile(r"^A-\d{4}$")


def order_total(order: dict[str, Any]) -> float:
    return round(sum(item["price"] for item in order["items"]), 2)


def days_since_delivery(order: dict[str, Any]) -> int | None:
    if not order["delivered_on"]:
        return None
    return (TODAY - date.fromisoformat(order["delivered_on"])).days


class HelplineWorld:
    """One fresh copy of the shop's state, plus the tools that act on it.

    `faults` makes a tool fail its first N calls with a timeout, for the
    chapters about retries: `HelplineWorld(faults={"issue_refund": 1})`.
    """

    def __init__(self, faults: dict[str, int] | None = None) -> None:
        self.orders: dict[str, dict[str, Any]] = {o["id"]: copy.deepcopy(o) for o in ORDERS}
        self.refunds: list[dict[str, Any]] = []
        self.escalations: list[dict[str, Any]] = []
        self.faults = dict(faults or {})

    # --- state inspection, for tests and graders ---------------------------

    def snapshot(self) -> dict[str, Any]:
        return {
            "status": {i: o["status"] for i, o in sorted(self.orders.items())},
            "address": {i: o["address"] for i, o in sorted(self.orders.items())},
            "refunds": sorted([r["order_id"], r["amount"]] for r in self.refunds),
            "escalations": sorted(e["order_id"] for e in self.escalations),
        }

    # --- the operations ----------------------------------------------------

    def _order(self, order_id: str) -> dict[str, Any]:
        if not isinstance(order_id, str) or not _ORDER_ID.match(order_id):
            raise ToolError(f"{order_id!r} is not an order id; ids look like A-1234")
        order = self.orders.get(order_id)
        if order is None:
            raise ToolError(f"no order with id {order_id}")
        return order

    def _maybe_fail(self, name: str) -> None:
        if self.faults.get(name, 0) > 0:
            self.faults[name] -= 1
            raise ToolError(f"{name} timed out; nothing was changed, it is safe to retry")

    def lookup_order(self, order_id: str) -> dict[str, Any]:
        self._maybe_fail("lookup_order")
        order = self._order(order_id)
        return {**order, "total": order_total(order), "days_since_delivery": days_since_delivery(order)}

    def list_orders(self, customer_email: str) -> list[dict[str, Any]]:
        self._maybe_fail("list_orders")
        found = [o for o in self.orders.values() if o["customer"] == customer_email.strip().lower()]
        return [{"id": o["id"], "status": o["status"], "total": order_total(o), "items": [i["name"] for i in o["items"]]} for o in found]

    def get_policy(self, topic: str) -> str:
        self._maybe_fail("get_policy")
        key = topic.strip().lower()
        if key not in POLICY:
            raise ToolError(f"no policy on {topic!r}; topics are: {', '.join(POLICY)}")
        return POLICY[key]

    def issue_refund(self, order_id: str, amount: float, reason: str) -> dict[str, Any]:
        self._maybe_fail("issue_refund")
        order = self._order(order_id)
        already = sum(r["amount"] for r in self.refunds if r["order_id"] == order_id)
        remaining = round(order_total(order) - already, 2)
        if not 0 < amount <= remaining:
            raise ToolError(f"amount must be more than 0 and at most {remaining:.2f}, the amount not yet refunded on this order")
        # The tool does not enforce the return window, the restocking fee or
        # the $200 limit. Those are policy the agent is told to follow, and
        # chapters 12 and 15 show how to enforce them outside the model.
        refund = {"refund_id": f"R-{len(self.refunds) + 1:04d}", "order_id": order_id, "amount": round(amount, 2), "reason": reason}
        self.refunds.append(refund)
        return {"ok": True, **refund, "arrives_in_business_days": REFUND_DAYS}

    def cancel_order(self, order_id: str) -> dict[str, Any]:
        self._maybe_fail("cancel_order")
        order = self._order(order_id)
        if order["status"] != "processing":
            raise ToolError(f"order {order_id} is {order['status']} and can no longer be cancelled")
        order["status"] = "cancelled"
        return {"ok": True, "order_id": order_id, "status": "cancelled"}

    def update_address(self, order_id: str, address: str) -> dict[str, Any]:
        self._maybe_fail("update_address")
        order = self._order(order_id)
        if order["status"] != "processing":
            raise ToolError(f"order {order_id} is {order['status']}; the address can no longer be changed")
        order["address"] = address
        return {"ok": True, "order_id": order_id, "address": address}

    def escalate_to_human(self, order_id: str, reason: str) -> dict[str, Any]:
        self._maybe_fail("escalate_to_human")
        self._order(order_id)
        ticket = {"ticket": f"ESC-{len(self.escalations) + 1:03d}", "order_id": order_id, "reason": reason}
        self.escalations.append(ticket)
        return {"ok": True, **ticket}

    # --- the tools, as the agent sees them ---------------------------------

    def tools(self, names: list[str] | None = None) -> list[Tool]:
        """All tools, or only those in `names`, bound to this world."""
        all_tools = [
            tool(self.lookup_order, description="Get one order: items with prices and whether each was opened, status, delivery date, days since delivery, address and total. Order ids look like A-1234."),
            tool(self.list_orders, description="List a customer's orders by their email address. Use this when the customer has not given an order id."),
            tool(self.get_policy, description="Get the shop's policy text on one topic: returns, refunds, shipping, warranty or orders."),
            tool(self.issue_refund, description="Refund an amount in US dollars on an order. This moves real money and cannot be undone."),
            tool(self.cancel_order, description="Cancel an order. Only works while the order's status is 'processing'."),
            tool(self.update_address, description="Change the delivery address of an order. Only works while the order's status is 'processing'."),
            tool(self.escalate_to_human, description="Hand the case to a human support agent, with the reason. Use for refunds over $200 and anything outside policy."),
        ]
        return [t for t in all_tools if names is None or t.name in names]


SYSTEM_PROMPT = f"""You are Helpline, the support agent for an online electronics shop.

Rules:
- Look up an order before you act on it or state facts about it.
- Refunds are allowed within {RETURN_WINDOW_DAYS} days of delivery. Opened items have a {RESTOCKING_FEE:.0%} restocking fee.
- If the customer asks about one item, refund that item's price, not the order total.
- Refunds over ${REFUND_LIMIT:.0f} must be escalated to a human. Never issue them yourself.
- Only make changes the customer asked for.
- If you cannot help, say so and escalate."""
