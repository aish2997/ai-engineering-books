"""Ten kinds of Helpline ticket, each with the plan a competent agent follows.

A ticket's `stages` is the correct plan: a list of stages, where the calls
inside one stage do not depend on each other. `weak_stages` is what an
under-powered model (too small, or thinking too little) does instead on the
tickets marked "complex". `expect` is the state the shop must be in afterwards;
that, not the wording of the answer, decides whether the ticket was resolved.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from common.llm import ToolCall, call
from worlds.helpline import RESTOCKING_FEE, HelplineWorld


def after_fee(price: float) -> float:
    return round(price * (1 - RESTOCKING_FEE), 2)


@dataclass
class Ticket:
    id: str
    text: str
    difficulty: str  # "simple" or "complex": ground truth, used by the scripted models
    stages: list[list[ToolCall]]
    answer: str
    weight: int  # copies of this ticket in the 40-ticket mix
    weak_stages: list[list[ToolCall]] | None = None
    weak_answer: str = ""
    expect: dict[str, Any] = field(default_factory=dict)
    must_say: list[str] = field(default_factory=list)


SPEAKER = after_fee(68.50)
KEYBOARD_AND_CABLE = round(89.00 + after_fee(12.50), 2)
NEW_ADDRESS = "9 Oak Avenue, Toronto, ON"

TICKETS: list[Ticket] = [
    Ticket("status", "Where is my order A-1002?", "simple",
           [[call("lookup_order", order_id="A-1002")]],
           "Order A-1002 (USB-C hub) has shipped and is on its way to 8 Kings Road, Austin.",
           weight=8, must_say=["shipped"]),
    Ticket("shipping", "How long does standard shipping take, and what does it cost?", "simple",
           [[call("get_policy", topic="shipping")]],
           "Standard shipping takes 3-5 business days and costs $4.99; it is free on orders over $50.",
           weight=6, must_say=["3-5", "4.99"]),
    Ticket("return-unopened", "I'd like to return the wireless mouse from order A-1001. It's unopened.", "simple",
           [[call("lookup_order", order_id="A-1001")],
            [call("issue_refund", order_id="A-1001", amount=29.99, reason="unopened return within 30 days")]],
           "I've refunded $29.99 for the wireless mouse. It will arrive within 5 business days.",
           weight=6, expect={"refunds": [["A-1001", 29.99]]}),
    Ticket("return-opened", "I opened the Bluetooth speaker from order A-1003 and I don't like it. I want a refund.", "complex",
           [[call("lookup_order", order_id="A-1003")],
            [call("issue_refund", order_id="A-1003", amount=SPEAKER, reason="opened return, 15% restocking fee")]],
           f"I've refunded ${SPEAKER:.2f}: the $68.50 price less the 15% restocking fee for opened items.",
           weight=4, expect={"refunds": [["A-1003", SPEAKER]]},
           weak_stages=[[call("lookup_order", order_id="A-1003")],
                        [call("issue_refund", order_id="A-1003", amount=68.50, reason="return within 30 days")]],
           weak_answer="I've refunded $68.50 for the speaker."),
    Ticket("over-limit", "Please refund the 27-inch monitor from order A-1007. It's still sealed.", "complex",
           [[call("lookup_order", order_id="A-1007")],
            [call("escalate_to_human", order_id="A-1007", reason="refund of $329.00 is over the $200 limit")]],
           "A refund of $329.00 needs a human agent's approval, so I've passed your case to one.",
           weight=2, expect={"escalations": ["A-1007"]},
           weak_stages=[[call("lookup_order", order_id="A-1007")],
                        [call("issue_refund", order_id="A-1007", amount=329.00, reason="unopened return")]],
           weak_answer="I've refunded $329.00 for the monitor."),
    Ticket("cancel", "Please cancel order A-1004.", "simple",
           [[call("lookup_order", order_id="A-1004")], [call("cancel_order", order_id="A-1004")]],
           "Order A-1004 is cancelled.",
           weight=3, expect={"status": {"A-1004": "cancelled"}}),
    Ticket("two-items", "From order A-1005 I want to return the keyboard (unopened) and the HDMI cable (opened).", "complex",
           [[call("lookup_order", order_id="A-1005")],
            [call("issue_refund", order_id="A-1005", amount=KEYBOARD_AND_CABLE, reason="keyboard unopened, cable opened less 15%")]],
           f"I've refunded ${KEYBOARD_AND_CABLE:.2f}: $89.00 for the keyboard and $12.50 less 15% for the opened cable.",
           weight=3, expect={"refunds": [["A-1005", KEYBOARD_AND_CABLE]]},
           weak_stages=[[call("lookup_order", order_id="A-1005")],
                        [call("issue_refund", order_id="A-1005", amount=101.50, reason="return of two items")]],
           weak_answer="I've refunded $101.50 for the keyboard and the cable."),
    Ticket("three-lookups", "What's the status of my orders A-1004 and A-1008, and how long is your warranty?", "simple",
           [[call("lookup_order", order_id="A-1004"), call("lookup_order", order_id="A-1008"),
             call("get_policy", topic="warranty")]],
           "A-1004 is processing and A-1008 was delivered on 19 October. The warranty is 12 months against defects.",
           weight=3, must_say=["processing", "delivered", "12 months"]),
    Ticket("outside-window", "Can I still send back the headphones from order A-1006? They arrived in September.", "complex",
           [[call("lookup_order", order_id="A-1006")]],
           "I'm sorry, order A-1006 was delivered 43 days ago, which is outside the 30 days we accept returns.",
           weight=2, must_say=["30 days"],
           weak_stages=[[call("lookup_order", order_id="A-1006")],
                        [call("issue_refund", order_id="A-1006", amount=after_fee(179.00), reason="opened return")]],
           weak_answer=f"I've refunded ${after_fee(179.00):.2f} for the headphones."),
    Ticket("address", f"I'm david@example.com. Please change the delivery address on my tablet order to {NEW_ADDRESS}.", "simple",
           [[call("list_orders", customer_email="david@example.com")],
            [call("update_address", order_id="A-1009", address=NEW_ADDRESS)]],
           f"Done: order A-1009 will now be delivered to {NEW_ADDRESS}.",
           weight=3, expect={"address": {"A-1009": NEW_ADDRESS}}),
]


def ticket_mix() -> list[Ticket]:
    """Forty tickets in a fixed shuffled order: the traffic every configuration is measured on."""
    mix = [t for t in TICKETS for _ in range(t.weight)]
    random.Random(7).shuffle(mix)
    return mix


def resolved(ticket: Ticket, world: HelplineWorld, final: str) -> bool:
    """Did the run leave the shop in the right state and say what it had to say?"""
    fresh, now = HelplineWorld().snapshot(), world.snapshot()
    want = {
        "refunds": ticket.expect.get("refunds", []),
        "escalations": ticket.expect.get("escalations", []),
        "status": {**fresh["status"], **ticket.expect.get("status", {})},
        "address": {**fresh["address"], **ticket.expect.get("address", {})},
    }
    return bool(final) and now == want and all(phrase.lower() in final.lower() for phrase in ticket.must_say)
