"""Helpline's first tool set: one tool per endpoint of the shop's REST API.

This is the "before" picture. Every tool here works, in the sense that a
programmer who has read the API reference could use it. The agent has not read
the API reference; it has only the names, descriptions and schemas below.

The API sits on top of the shared `HelplineWorld`, so a refund issued here is
recorded in `world.refunds` exactly as in the rest of the book.
"""

from __future__ import annotations

import json
from typing import Any

from agentkit import Tool, ToolError, tool
from worlds.helpline import POLICY, HelplineWorld, order_total

PAGE_SIZE = 2  # the API's default page size


class ShopApi:
    """The shop's REST API, as its backend team designed it for other programs."""

    def __init__(self, world: HelplineWorld) -> None:
        self.world = world
        # The database uses numeric primary keys. "A-1003" is only a display number.
        self.order_pk = {number: 88000 + i for i, number in enumerate(sorted(world.orders), start=1)}
        self.order_number = {pk: number for number, pk in self.order_pk.items()}
        emails = sorted({o["customer"] for o in world.orders.values()})
        self.customer_pk = {email: 300 + i for i, email in enumerate(emails, start=1)}

    # --- raw records, the way the API serialises its tables ------------------

    def _order_record(self, number: str) -> dict[str, Any]:
        o = self.world.orders[number]
        pk = self.order_pk[number]
        street, city, region = (part.strip() for part in o["address"].split(","))
        address = {"line1": street, "line2": None, "city": city, "region": region, "country": "CA" if region == "ON" else "US"}
        return {
            "id": pk, "number": number, "customer_id": self.customer_pk[o["customer"]], "state": o["status"],
            "created_at": "2026-10-15T09:12:44Z", "updated_at": "2026-10-30T17:03:10Z",
            "delivered_at": f"{o['delivered_on']}T00:00:00Z" if o["delivered_on"] else None,
            "currency": "USD", "subtotal": int(round(order_total(o) * 100)), "tax": 0, "shipping": 0,
            "total": int(round(order_total(o) * 100)),
            "shipping_address": address, "billing_address": address,
            "payment": {"method": "card", "brand": "visa", "last4": "4242", "processor_ref": f"ch_{pk}x9"},
            "fulfilment": {"warehouse_id": "WH-2", "carrier": "UPS", "service_level": "STD", "label_ref": f"1Z{pk}"},
            "flags": {"gift": False, "fraud_review": False, "b2b": False},
            "_links": {"self": f"/orders/{pk}", "items": f"/orders/{pk}/items", "customer": f"/customers/{self.customer_pk[o['customer']]}"},
        }

    def _page(self, rows: list[dict[str, Any]], page: int) -> dict[str, Any]:
        start = (page - 1) * PAGE_SIZE
        return {"data": rows[start:start + PAGE_SIZE], "meta": {"page": page, "per_page": PAGE_SIZE, "total": len(rows)}}

    # --- the endpoints -------------------------------------------------------

    def get_customers(self, email: str = "", page: int = 1) -> dict[str, Any]:
        rows = [{"id": pk, "email": e, "created_at": "2025-03-02T11:00:00Z", "marketing_opt_in": True, "tier": "standard"}
                for e, pk in self.customer_pk.items() if not email or e == email]
        return self._page(rows, page)

    def get_orders(self, customer_id: int = 0, page: int = 1) -> dict[str, Any]:
        rows = [self._order_record(n) for n in sorted(self.world.orders)]
        if customer_id:
            rows = [r for r in rows if r["customer_id"] == customer_id]
        return self._page(rows, page)

    def get_order(self, id: int) -> dict[str, Any]:
        if id not in self.order_number:
            raise ToolError("404 Not Found")
        return self._order_record(self.order_number[id])

    def get_order_items(self, order_id: int) -> dict[str, Any]:
        if order_id not in self.order_number:
            raise ToolError("404 Not Found")
        order = self.world.orders[self.order_number[order_id]]
        rows = [{"id": order_id * 10 + i, "order_id": order_id, "sku": item["sku"], "title": item["name"], "qty": 1,
                 "unit_price": int(round(item["price"] * 100)), "cond": "O" if item["opened"] else "S", "tax_code": "TX-GEN"}
                for i, item in enumerate(order["items"], start=1)]
        return {"data": rows}

    def post_refunds(self, order_id: int, line_item_id: int, amount: int, reason: str = "") -> dict[str, Any]:
        if order_id not in self.order_number:
            raise ToolError("404 Not Found")
        if not isinstance(amount, int) or isinstance(amount, bool):
            raise ToolError("422 Unprocessable Entity: amount must be an integer")
        # Like most payment APIs, amounts are in the smallest currency unit: cents.
        done = self.world.issue_refund(self.order_number[order_id], amount / 100, reason or "refund")
        return {"id": done["refund_id"], "object": "refund", "status": "succeeded"}

    def patch_order(self, id: int, body: dict) -> dict[str, Any]:
        if id not in self.order_number:
            raise ToolError("404 Not Found")
        number = self.order_number[id]
        # Unknown fields are ignored, as many REST APIs do, and the call still returns 200.
        if body.get("state") == "cancelled":
            self.world.cancel_order(number)
        if isinstance(body.get("shipping_address"), str):
            self.world.update_address(number, body["shipping_address"])
        return self._order_record(number)

    def get_policies(self) -> dict[str, Any]:
        return {"data": [{"slug": k, "body": v, "version": 7, "locale": "en-US"} for k, v in POLICY.items()]}

    def post_tickets(self, order_id: int, body: str) -> dict[str, Any]:
        if order_id not in self.order_number:
            raise ToolError("404 Not Found")
        done = self.world.escalate_to_human(self.order_number[order_id], body)
        return {"id": done["ticket"], "object": "ticket", "queue": "tier2"}

    def tools(self) -> list[Tool]:
        """One tool per endpoint, described the way the API reference describes it."""
        return [
            tool(self.get_customers, description="GET /customers"),
            tool(self.get_orders, description="GET /orders"),
            tool(self.get_order, description="GET /orders/{id}"),
            tool(self.get_order_items, description="GET /orders/{order_id}/items"),
            tool(self.post_refunds, description="POST /refunds"),
            tool(self.patch_order, description="PATCH /orders/{id}"),
            tool(self.get_policies, description="GET /policies"),
            tool(self.post_tickets, description="POST /tickets"),
        ]


if __name__ == "__main__":
    api = ShopApi(HelplineWorld())
    for t in api.tools():
        print(json.dumps(t.spec()))
