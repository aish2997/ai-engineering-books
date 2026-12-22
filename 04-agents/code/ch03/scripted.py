"""The scripted model for chapter 3.

Offline, the "model" is a function that looks at the conversation so far and
decides the next move. It is written to behave the way a capable model does
with each tool set: it reads tool results and uses what it finds there, and it
makes the mistakes the tool set invites (guessing an id format, a field name,
or the unit of an amount). A live model would not make exactly these mistakes
in exactly this order.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Sequence

from common import Message, ScriptedModel, ToolCall, call

Response = str | ToolCall | list[ToolCall]

TASKS: dict[str, str] = {
    "return": "I'd like to return the Bluetooth speaker from order A-1003. I opened it, it's just not for me.",
    "where": "Hi, it's maya@example.com. Where is my USB-C hub?",
    "cancel": "Please cancel order A-1004, I ordered the wrong keyboard.",
    "monitor": "I want to send back the monitor from order 1007 and get my money back. It's still sealed.",
}


def _results(messages: Sequence[Message]) -> list[Message]:
    return [m for m in messages if m["role"] == "tool"]


def _find_order(results: list[Message], number: str) -> dict[str, Any] | None:
    """Look through the REST results seen so far for the order with this display number."""
    for m in results:
        if m.get("is_error") or m["name"] != "get_orders":
            continue
        for row in json.loads(m["content"])["data"]:
            if row["number"] == number:
                return row
    return None


def _page_until_found(results: list[Message], number: str) -> ToolCall | dict[str, Any]:
    """The REST agent's only way to turn 'A-1003' into a database id: read every page."""
    found = _find_order(results, number)
    if found:
        return found
    pages = sum(1 for m in results if m["name"] == "get_orders")
    return call("get_orders", page=pages + 1) if pages else call("get_orders")


# --- behaviour with the REST-mirroring tools ------------------------------------


def _rest_return(results: list[Message]) -> Response:
    if not results:
        return call("get_order", id="A-1003")  # the only id the customer gave
    order = _page_until_found(results, "A-1003")
    if isinstance(order, ToolCall):
        return order
    names = [m["name"] for m in results]
    if "get_order_items" not in names:
        return call("get_order_items", order_id=order["id"])
    if "get_policies" not in names:
        return call("get_policies")
    item = json.loads(next(m["content"] for m in results if m["name"] == "get_order_items"))["data"][0]
    refunds = [m for m in results if m["name"] == "post_refunds"]
    if not refunds:  # 68.50 less the 15% fee, in dollars, as a person would write it
        return call("post_refunds", order_id=order["id"], line_item_id=item["id"], amount=58.23, reason="opened item return")
    if refunds[-1].get("is_error"):  # "amount must be an integer": so round it
        return call("post_refunds", order_id=order["id"], line_item_id=item["id"], amount=58, reason="opened item return")
    return "I've refunded $58.23 for the Bluetooth speaker: the $68.50 price less the 15% restocking fee for an opened item. It will reach you within 5 business days."


def _rest_where(results: list[Message]) -> Response:
    if not results:
        return call("get_customers", email="maya@example.com")
    if len(results) == 1:
        customer = json.loads(results[0]["content"])["data"][0]
        return call("get_orders", customer_id=customer["id"])
    if len(results) == 2:  # page 1 of 1: the hub is order 88002; items are a separate endpoint
        return call("get_order_items", order_id=88002)
    return "Your USB-C hub is in order A-1002, which has shipped and is on its way. Standard shipping takes 3-5 business days."


def _rest_cancel(results: list[Message]) -> Response:
    if not results:
        return call("get_order", id="A-1004")
    order = _page_until_found(results, "A-1004")
    if isinstance(order, ToolCall):
        return order
    if not any(m["name"] == "patch_order" for m in results):
        return call("patch_order", id=order["id"], body={"status": "cancelled"})
    return "Done. Order A-1004 has been cancelled and you won't be charged for the keyboard."  # the 200 OK looked like success


def _rest_monitor(results: list[Message]) -> Response:
    if not results:
        return call("get_order", id=1007)
    order = _page_until_found(results, "A-1007")
    if isinstance(order, ToolCall):
        return order
    names = [m["name"] for m in results]
    if "get_order_items" not in names:
        return call("get_order_items", order_id=order["id"])
    if "post_tickets" not in names:
        return call("post_tickets", order_id=order["id"], body="Customer wants to return a sealed 27-inch monitor, $329.00. Over the $200 limit, needs approval.")
    ticket = json.loads(results[-1]["content"])["id"]
    return f"A refund of $329.00 needs approval from a colleague, so I've passed your case on (ticket {ticket}). They will be in touch."


# --- behaviour with the redesigned tools --------------------------------------


def _new_return(results: list[Message]) -> Response:
    if not results:
        return call("get_order", order_id="A-1003")
    if len(results) == 1:
        return call("refund_item", order_id="A-1003", sku="SPK-12", reason="changed_mind")
    paid = json.loads(results[-1]["content"])
    return (f"I've refunded ${paid['amount']:.2f} for the Bluetooth speaker: the $68.50 price less a ${paid['restocking_fee']:.2f} "
            f"restocking fee because it was opened. It will reach you within {paid['arrives_in_business_days']} business days.")


def _new_where(results: list[Message]) -> Response:
    if not results:
        return call("find_orders", customer_email="maya@example.com")
    return "Your USB-C hub is in order A-1002, which has shipped and is on its way. Standard shipping takes 3-5 business days."


def _new_cancel(results: list[Message]) -> Response:
    if not results:
        return call("get_order", order_id="A-1004")
    if len(results) == 1:
        return call("cancel_order", order_id="A-1004")
    return "Done. Order A-1004 has been cancelled and you won't be charged for the keyboard."


def _new_monitor(results: list[Message]) -> Response:
    if not results:
        return call("get_order", order_id="1007")  # copied from the customer's message
    if len(results) == 1:  # the error said what an id looks like
        return call("get_order", order_id="A-1007")
    if len(results) == 2:
        return call("refund_item", order_id="A-1007", sku="MON-27", reason="changed_mind")
    if len(results) == 3:  # the error said to escalate
        return call("escalate_to_human", order_id="A-1007", reason="Customer wants to return a sealed 27-inch monitor, $329.00. Over the $200 limit, needs approval.")
    ticket = json.loads(results[-1]["content"])["ticket"]
    return f"A refund of $329.00 needs approval from a colleague, so I've passed your case on (ticket {ticket}). They will be in touch."


_REST: dict[str, Callable[[list[Message]], Response]] = {"return": _rest_return, "where": _rest_where, "cancel": _rest_cancel, "monitor": _rest_monitor}
_NEW: dict[str, Callable[[list[Message]], Response]] = {"return": _new_return, "where": _new_where, "cancel": _new_cancel, "monitor": _new_monitor}


def scripted_model() -> ScriptedModel:
    """One model for both tool sets: it looks at which tools it was given."""

    def policy(messages: Sequence[Message], system: str, tools: Sequence[dict]) -> Response:
        task = next(key for key, text in TASKS.items() if text == messages[0]["content"])
        table = _REST if any(t["name"] == "post_refunds" for t in tools) else _NEW
        return table[task](_results(messages))

    return ScriptedModel(policy)
