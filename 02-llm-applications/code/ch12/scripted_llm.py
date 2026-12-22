"""The prompt for LLM ticket routing, and the offline stand-in for the model.

Offline, the "model" cannot read. It finds the ticket in the dataset and
returns the human label, except on a fixed share of tickets where it returns
the ticket's other topic or a neighbouring category: 2% of clear tickets, 15%
of mixed ones and half of the vague ones. Those rates are this book's
illustration of a capable model that was never told Helpline's labelling
conventions. They are not a measurement of any real model.
"""

from __future__ import annotations

import hashlib
import json
from typing import Sequence

from common import Message, ScriptedModel, ToolSpec, get_model

from .data import CATEGORIES, load_tickets

SYSTEM = """You route customer tickets for Helpline, an online electronics shop.
Pick the one category that describes what the customer wants done.

order_status: where a placed order is, late or missing deliveries, tracking.
shipping_info: general questions about delivery options, prices and regions.
return_request: wants to send an item back, or asks how returns work.
refund_status: a refund that is late, missing or smaller than expected.
warranty_claim: an item that is faulty or stopped working.
cancel_or_change: cancel an order, or change its address or contents.
payment_billing: charges, invoices, payment methods, discount codes.
product_question: features, compatibility, stock, set-up.

If a ticket mentions two topics, choose the one the customer is asking you to act on.
Reply with JSON only: {"category": "<one of the eight names>"}"""

ERROR_RATE = {"clear": 0.02, "mixed": 0.15, "vague": 0.50}

_NEIGHBOUR = {
    "order_status": "shipping_info",
    "shipping_info": "order_status",
    "return_request": "refund_status",
    "refund_status": "return_request",
    "warranty_claim": "return_request",
    "cancel_or_change": "order_status",
    "payment_billing": "refund_status",
    "product_question": "warranty_claim",
}


def _fraction(ticket_id: str) -> float:
    """A stable number in [0, 1) per ticket, so the same tickets always go wrong."""
    return int(hashlib.sha256(ticket_id.encode()).hexdigest()[:8], 16) / 16**8


def scripted_answer(ticket: dict) -> str:
    if _fraction(ticket["id"]) < ERROR_RATE[ticket["kind"]]:
        return ticket["other_topic"] or _NEIGHBOUR[ticket["label"]]
    return ticket["label"]


def make_model():
    by_text = {t["text"]: t for t in load_tickets()}

    def policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> str:
        ticket = by_text.get(messages[-1]["content"])
        category = scripted_answer(ticket) if ticket else "order_status"
        return json.dumps({"category": category})

    return get_model(ScriptedModel(policy, name="scripted-small"))


def parse_category(text: str) -> str | None:
    """Code checks the model's output: valid JSON, and a category we know."""
    try:
        category = json.loads(text).get("category")
    except (json.JSONDecodeError, AttributeError):
        return None
    return category if category in CATEGORIES else None
