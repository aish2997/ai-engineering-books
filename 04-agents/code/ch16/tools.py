"""The capstone's tools, and the permission and policy checks inside them.

Every tool is built for one signed-in customer (the `Desk`). The model
chooses which tool to call and with which order and items; the code decides
whether that customer may touch that order, whether policy allows the
action, and how much money moves. Nothing the model writes can change the
customer, the amount or the approval limit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from typing import TYPE_CHECKING, Any, Callable, Literal

from agentkit import Tool, ToolError, tool
from worlds.helpline import REFUND_DAYS, REFUND_LIMIT, RESTOCKING_FEE, RETURN_WINDOW_DAYS, HelplineWorld, days_since_delivery, order_total

if TYPE_CHECKING:
    from ch16.durability import Payments


def refund_key(run_id: str, order_id: str, skus: list[str]) -> str:
    """The idempotency key for a refund: the same run refunding the same items is the same payment."""
    return f"{run_id}/refund/{order_id}/{'+'.join(sorted(skus))}"


@dataclass
class Desk:
    """What one run's tools may touch. Built by code at sign-in; the model sets none of it."""

    world: HelplineWorld
    payments: "Payments"
    customer: str  # the authenticated email, from the login system
    run_id: str
    audit: Callable[[str, str], None] = lambda kind, detail: None
    key_for: Callable[[str, str, list[str]], str] = refund_key


@dataclass
class Quote:
    """What a refund would pay, and why. Computed by code from the order and the policy."""

    order_id: str
    skus: list[str]
    amount: float
    lines: list[str] = field(default_factory=list)


def own_order(desk: Desk, order_id: str) -> dict[str, Any]:
    """Return the order only if it belongs to the signed-in customer (the tenant check)."""
    order = desk.world.orders.get(order_id) if isinstance(order_id, str) else None
    if order is None or order["customer"] != desk.customer:
        if order is not None:
            desk.audit("denied", f"{order_id} belongs to another customer")
        # The same message either way, so the reply does not reveal which order ids exist.
        raise ToolError(f"there is no order {order_id} on this customer's account. Call find_orders to see their orders.")
    return order


def _money(value: Decimal) -> Decimal:
    return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def quote_refund(desk: Desk, order_id: str, skus: list[str]) -> Quote:
    """Apply the returns policy. Raises ToolError, with what to do next, when the refund is not allowed."""
    order = own_order(desk, order_id)
    if order["status"] != "delivered":
        hint = " Use cancel_order instead." if order["status"] == "processing" else ""
        raise ToolError(f"order {order_id} is {order['status']}; only delivered items can be refunded.{hint}")
    days = days_since_delivery(order)
    if days > RETURN_WINDOW_DAYS:
        raise ToolError(
            f"order {order_id} was delivered {days} days ago and the return window is {RETURN_WINDOW_DAYS} days, so it "
            "cannot be refunded. Do not retry. Explain the policy; if the customer reports a defect, escalate (12-month warranty)."
        )
    items = {item["sku"]: item for item in order["items"]}
    if not skus or any(s not in items for s in skus) or len(set(skus)) != len(skus):
        raise ToolError(f"skus must be one or more of: {', '.join(items)}, each at most once")
    repeated = sorted(set(skus) & desk.payments.refunded_skus(order_id))
    if repeated:
        raise ToolError(f"already refunded on order {order_id}: {', '.join(repeated)}. Do not refund them again.")
    total, lines = Decimal("0"), []
    for sku in skus:
        item, price = items[sku], _money(Decimal(str(items[sku]["price"])))
        if item["opened"]:
            paid = _money(price * (1 - Decimal(str(RESTOCKING_FEE))))
            lines.append(f"{sku} {item['name']}: ${paid} (${price} less {RESTOCKING_FEE:.0%} restocking fee, opened)")
        else:
            paid = _money(price)
            lines.append(f"{sku} {item['name']}: ${paid} (unopened, refunded in full)")
        total += paid
    return Quote(order_id, list(skus), float(total), lines)


def pay_refund(desk: Desk, order_id: str, skus: list[str], reason: str, approved_by: str | None = None) -> dict[str, Any]:
    """Pay a refund once. Used by the refund_items tool and, with `approved_by`, by the approval gate."""
    key = desk.key_for(desk.run_id, order_id, skus)
    paid = desk.payments.find(key)
    if paid is not None:
        desk.audit("replayed", f"{paid['refund_id']} was already paid under this key; not paid again")
    else:
        quote = quote_refund(desk, order_id, skus)
        if quote.amount > REFUND_LIMIT and not approved_by:
            # The loop pauses before this point. This check holds even if the loop has a bug.
            desk.audit("denied", f"refund of ${quote.amount:.2f} on {order_id} attempted without approval")
            raise ToolError(f"a refund of ${quote.amount:.2f} is over ${REFUND_LIMIT:.0f} and needs a human's approval")
        paid = desk.payments.pay(key, quote, reason, approved_by)
    desk.audit("refund", f"refunded ${paid['amount']:.2f} on {order_id} ({', '.join(paid['skus'])})")
    result = {k: paid[k] for k in ("refund_id", "order_id", "amount", "breakdown")}
    if paid.get("approved_by"):
        result["approved_by"] = paid["approved_by"]
    return {"ok": True, **result, "arrives_in_business_days": REFUND_DAYS}


def build_tools(desk: Desk) -> list[Tool]:
    """The seven shop tools, bound to one customer."""

    @tool
    def find_orders() -> list[dict[str, Any]]:
        """List the signed-in customer's orders: id, status, item names and total. Use it when the customer has
        not given an order id. Takes no arguments: the customer is known from their login."""
        return desk.world.list_orders(desk.customer)

    @tool
    def get_order(order_id: str) -> dict[str, Any]:
        """Get one of the customer's orders: status, delivery date, days since delivery, total, and each item's
        sku, name, price and whether it was opened. Order ids look like A-1234. Call this before acting on an order."""
        order = own_order(desk, order_id)
        return {
            "id": order["id"], "status": order["status"], "delivered_on": order["delivered_on"],
            "days_since_delivery": days_since_delivery(order), "total": order_total(order), "items": order["items"],
        }

    @tool
    def get_policy(topic: Literal["returns", "refunds", "shipping", "warranty", "orders"]) -> str:
        """Get the shop's policy text on one topic. Quote policy from this, not from memory."""
        return desk.world.get_policy(topic)

    @tool
    def refund_items(order_id: str, skus: list[str], reason: str) -> dict[str, Any]:
        """Refund one or more items on a delivered order. WRITES: moves real money and cannot be undone. Pass the
        skus from get_order. The tool applies the policy and works out the amount (15% restocking fee on opened
        items); you do not pass an amount. Refunds over $200 pause until a human decides. Returns the amount and
        a per-item breakdown: tell the customer those figures and no others."""
        return pay_refund(desk, order_id, skus, reason)

    @tool
    def cancel_order(order_id: str) -> dict[str, Any]:
        """Cancel one of the customer's orders. WRITES. Only works while the order's status is 'processing'."""
        own_order(desk, order_id)
        result = desk.world.cancel_order(order_id)
        desk.audit("cancelled", f"cancelled {order_id}")
        return result

    @tool
    def update_address(order_id: str, address: str) -> dict[str, Any]:
        """Change the delivery address of one of the customer's orders. WRITES. Only works while the order's
        status is 'processing'. US and Canada addresses only."""
        own_order(desk, order_id)
        result = desk.world.update_address(order_id, address)
        desk.audit("readdressed", f"changed the address on {order_id}")
        return result

    @tool
    def escalate(order_id: str, reason: str) -> dict[str, Any]:
        """Hand the case to a human support agent, with a one-sentence reason. Use it for warranty claims and
        anything the other tools refuse that the customer still disputes."""
        own_order(desk, order_id)
        result = desk.world.escalate_to_human(order_id, reason)
        desk.audit("escalated", f"escalated {order_id} as {result['ticket']}")
        return result

    return [find_orders, get_order, get_policy, refund_items, cancel_order, update_address, escalate]
