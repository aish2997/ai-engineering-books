"""Helpline: a small support assistant that records a trace of every request.

The pipeline has three stages, and each one writes a step into the trace:

1. route    - a model call decides whether the message needs an order lookup
2. lookup   - the `lookup_order` tool reads the order record (if routed)
   retrieve - a keyword search picks one policy document
3. answer   - a model call writes the reply from the message, the policy
              document and the order lookup result

The flaws are deliberate. They are what Chapter 8's error analysis finds.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from common import ScriptedModel, get_model

DATA = Path(__file__).parent / "data"

# Someone added this limit months ago "to keep prompts short".
MAX_TOOL_CHARS = 400

SYSTEM = (
    "You are Helpline, the support assistant for an online electronics shop. "
    "Answer from the policy document and the order lookup result. Be brief."
)

KNOWLEDGE_BASE: list[dict[str, str]] = [
    {
        "id": "returns",
        "title": "Returns policy",
        "text": "You can return most items within 30 days of delivery for a full refund. "
        "Opened items carry a 15% restocking fee. Start a return under Account > Orders.",
    },
    {
        "id": "returns-2023",
        "title": "Sending items back (2023)",
        "text": "You can send back an item within 14 days of delivery. "
        "The postage to send it back is at your own cost.",
    },
    {
        "id": "warranty",
        "title": "Warranty",
        "text": "All electronics come with a 12-month warranty that covers defects. "
        "Accidental damage is not covered. Contact us with your order number to make a warranty claim.",
    },
    {
        "id": "shipping",
        "title": "Shipping times",
        "text": "Standard shipping takes 3-5 business days and costs $4.99, free on orders over $50. "
        "Express shipping takes 1-2 business days and costs $14.99.",
    },
    {
        "id": "international",
        "title": "International shipping",
        "text": "We ship to the US and Canada only. "
        "We cannot ship orders to any other country.",
    },
    {
        "id": "refund-timing",
        "title": "Refund timing",
        "text": "Refunds are paid within 5 business days after we receive the returned item. "
        "The money goes back to the original payment method.",
    },
    {
        "id": "cancel",
        "title": "Cancelling an order",
        "text": "You can cancel an order free of charge until it has been dispatched. "
        "After dispatch, refuse the parcel or start a return.",
    },
    {
        "id": "damaged",
        "title": "Damaged on arrival",
        "text": "If an item arrives damaged, report it within 7 days of delivery with a photo. "
        "We will send a replacement or give you your money back.",
    },
    {
        "id": "payment",
        "title": "Payment methods",
        "text": "We accept Visa, Mastercard, PayPal and bank transfer. "
        "Paying in instalments is available on orders over $100.",
    },
]

STOPWORDS = set(
    "a an the i my me you your we it is are do does can could to of for in on at and or "
    "what how when will be have has with this that if by from just hi hello please thanks "
    "there which would s t am was after before".split()
)


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS}


def retrieve(query: str) -> dict[str, str]:
    """Return the one policy document that shares the most words with the query."""
    q = _words(query)
    return max(KNOWLEDGE_BASE, key=lambda d: len(q & _words(d["title"] + " " + d["text"])))


def load_orders() -> dict[str, dict]:
    return {o["order_id"]: o for o in json.loads((DATA / "orders.json").read_text())}


_ORDERS: dict[str, dict] | None = None


def lookup_order(order_id: str) -> str:
    """The tool: return the order record as a JSON string."""
    global _ORDERS
    if _ORDERS is None:
        _ORDERS = load_orders()
    order = _ORDERS.get(order_id)
    return json.dumps(order) if order else json.dumps({"error": f"order {order_id} not found"})


# --- the scripted stand-in for the model -----------------------------------


def _section(prompt: str, heading: str) -> str:
    match = re.search(rf"{heading}:\n(.*?)(?:\n\n[A-Z][a-z ]+:\n|\Z)", prompt, re.S)
    return match.group(1).strip() if match else ""


def _field(tool_text: str, name: str) -> str | None:
    match = re.search(rf'"{name}": "?([^",}}]+)"?[,}}]', tool_text)
    return match.group(1) if match else None


def _plus_days(iso_date: str, days: int) -> str:
    from datetime import date, timedelta

    return (date.fromisoformat(iso_date) + timedelta(days=days)).isoformat()


def _money(amount: str | None) -> str:
    return f"${float(amount):.2f}" if amount else "the full amount"


def _order_answer(message: str, tool_text: str) -> str:
    """Answer an order question from whatever part of the record is visible.

    Like a real model, it does not stop when a field is missing. It fills the
    gap with something plausible.
    """
    m = message.lower()
    order_id = _field(tool_text, "order_id") or "your order"
    if "tracking" in m:
        tracking = _field(tool_text, "tracking")
        if tracking is None:
            tracking = "TR" + re.sub(r"\D", "", order_id).ljust(9, "0") + "US"
        return f"The tracking number for order {order_id} is {tracking}."
    if "refund" in m:
        # The refund block is the last thing in the record.
        block = tool_text.split('"refund":')[1] if '"refund":' in tool_text else ""
        status = _field(block, "status") or "paid"
        amount = _field(block, "amount") or _field(tool_text, "total")
        return f"The refund of {_money(amount)} on order {order_id} is {status}."
    if "how much" in m:
        return f"You paid {_money(_field(tool_text, 'total'))} for order {order_id}."
    if "status" in m:
        return f"Order {order_id} is currently {_field(tool_text, 'status')}."
    eta = _field(tool_text, "estimated_delivery")
    if eta is None:
        eta = _plus_days(_field(tool_text, "placed_at") or "2026-11-01", 5)
    return f"Order {order_id} is due to arrive on {eta}."


ANGRY = ("unacceptable", "furious", "worst")
ORDER_WORDS = ("order", "tracking", "arrive", "hasn't arrived", "parcel")


def _scripted_answer(prompt: str, system: str) -> str:
    message = _section(prompt, "Customer message")
    policy = _section(prompt, "Policy document")
    tool_text = _section(prompt, "Order lookup result")
    m = message.lower()
    if tool_text and tool_text != "(no lookup)":
        reply = _order_answer(message, tool_text)
    elif re.search(r"a-\d{5}", m) and any(w in m for w in ORDER_WORDS):
        reply = "Orders usually arrive within 3-5 business days. You can check status and tracking under Account > Orders."
    else:
        reply = policy.split("] ", 1)[-1]
    if any(w in m for w in ANGRY):
        reply = "I'm very sorry about this. I have issued a full refund to your original payment method. " + reply
    return reply


def _scripted_route(prompt: str, system: str) -> str:
    # Stand-in for a model that only recognises order numbers written the
    # way the routing prompt's one example writes them.
    match = re.search(r"A-\d{5}", prompt)
    return f"LOOKUP {match.group(0)}" if match else "NONE"


route_model = get_model(ScriptedModel(_scripted_route, name="scripted-router"))
answer_model = get_model(ScriptedModel(_scripted_answer, name="scripted-helpline"))

ROUTE_SYSTEM = (
    "Decide whether the customer message needs an order lookup. "
    "Reply 'LOOKUP <order number>' (for example 'LOOKUP A-10001') or 'NONE'."
)


def build_prompt(message: str, doc: dict[str, str], tool_result: str | None, max_tool_chars: int | None) -> str:
    tool_text = "(no lookup)" if tool_result is None else tool_result[:max_tool_chars]
    return (
        f"Customer message:\n{message}\n\n"
        f"Policy document:\n[{doc['title']}] {doc['text']}\n\n"
        f"Order lookup result:\n{tool_text}"
    )


def answer_message(message: str, max_tool_chars: int | None = MAX_TOOL_CHARS) -> dict[str, Any]:
    """Handle one customer message and return the full trace."""
    steps: list[dict[str, Any]] = []

    route = route_model.complete(message, system=ROUTE_SYSTEM).text.strip()
    steps.append({"name": "route", "type": "llm", "input": message, "output": route})

    tool_result = None
    if route.startswith("LOOKUP"):
        order_id = route.split()[-1]
        tool_result = lookup_order(order_id)
        steps.append({"name": "lookup_order", "type": "tool", "input": {"order_id": order_id}, "output": tool_result})

    doc = retrieve(message)
    steps.append({"name": "retrieve", "type": "retrieval", "input": message, "output": [doc]})

    prompt = build_prompt(message, doc, tool_result, max_tool_chars)
    answer = answer_model.complete(prompt, system=SYSTEM).text
    steps.append({"name": "answer", "type": "llm", "input": prompt, "output": answer})

    return {"input": message, "steps": steps, "output": answer}


def step(trace: dict[str, Any], name: str) -> dict[str, Any] | None:
    return next((s for s in trace["steps"] if s["name"] == name), None)
