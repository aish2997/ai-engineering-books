"""Helpline's order system, reduced to a dict and two functions.

In production these functions would query a database or call an internal
service. Nothing in this file knows a language model exists.
"""

from __future__ import annotations

import copy

ORDERS: dict[str, dict] = {
    "A-1001": {
        "order_id": "A-1001",
        "customer_id": "C-501",
        "item": "wireless mouse",
        "total_usd": 29.99,
        "status": "delivered",
        "delivered_on": "2026-11-24",
    },
    "A-1002": {
        "order_id": "A-1002",
        "customer_id": "C-501",
        "item": "USB-C hub",
        "total_usd": 45.00,
        "status": "shipped",
        "shipped_on": "2026-11-27",
        "shipping": "standard",
        "estimated_delivery": "2026-12-02 to 2026-12-04",
    },
    "A-1004": {
        "order_id": "A-1004",
        "customer_id": "C-501",
        "item": "mechanical keyboard",
        "total_usd": 89.00,
        "status": "processing",
        "ordered_on": "2026-11-30",
    },
    # Belongs to a different customer; used in the security section.
    "A-2001": {
        "order_id": "A-2001",
        "customer_id": "C-733",
        "item": "noise-cancelling headphones",
        "total_usd": 249.00,
        "status": "shipped",
        "shipped_on": "2026-11-28",
        "shipping": "express",
        "estimated_delivery": "2026-11-30 to 2026-12-01",
    },
}


_INITIAL = copy.deepcopy(ORDERS)


def reset_orders() -> None:
    """Undo any cancellations, so every script starts from the same data."""
    ORDERS.clear()
    ORDERS.update(copy.deepcopy(_INITIAL))


class OrderError(Exception):
    """A failure the customer (and so the model) is allowed to hear about."""


def lookup_order(order_id: str, customer_id: str | None = None) -> dict:
    """Return one order. With `customer_id`, only that customer's orders exist."""
    order = ORDERS.get(order_id)
    if order is None or (customer_id is not None and order["customer_id"] != customer_id):
        # Same message in both cases: do not reveal that someone else's order exists.
        raise OrderError(f"No order {order_id} was found on this account.")
    return {k: v for k, v in order.items() if k != "customer_id"}


def cancel_order(order_id: str, customer_id: str | None = None) -> dict:
    """Cancel an order. Shop policy: only while it is still 'processing'."""
    order = lookup_order(order_id, customer_id)
    if order["status"] != "processing":
        raise OrderError(
            f"Order {order_id} is '{order['status']}' and can no longer be cancelled. "
            "Orders can be cancelled only while processing."
        )
    ORDERS[order_id]["status"] = "cancelled"
    return {"order_id": order_id, "status": "cancelled", "refund_usd": order["total_usd"]}
