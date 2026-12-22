"""Job 2: process a standard return as a workflow.

Your code fixes the order of the steps. The model is called twice, for the
two things code is bad at: reading free text and writing free text.

Run from the code/ folder:  python -m ch01.job2_workflow
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from agentkit import ToolError
from common import Message, ScriptedModel, get_model, user
from worlds.helpline import REFUND_LIMIT, RESTOCKING_FEE, RETURN_WINDOW_DAYS, HelplineWorld

EXTRACT_SYSTEM = (
    "Extract the order id and the item the customer wants to return. "
    'Reply with JSON only: {"order_id": string or null, "item": string or null}. '
    "Order ids look like A-1234."
)
REPLY_SYSTEM = (
    "Write a short, friendly reply to the customer that states the outcome below. "
    "Use only the facts in the outcome."
)


@dataclass
class Outcome:
    decision: str  # "refunded", "escalated", "declined" or "need_info"
    reply: str
    model_calls: int = 0
    tokens: int = 0


class Counter:
    """Wraps a model and counts calls and tokens, so the jobs can be compared."""

    def __init__(self, model) -> None:
        self.model, self.calls, self.tokens = model, 0, 0

    def chat(self, messages, system: str = "", tools=None):
        reply = self.model.chat(messages, system=system, tools=tools)
        self.calls += 1
        self.tokens += reply.input_tokens + reply.output_tokens
        return reply


def extract(model, message: str) -> dict:
    """Step 1 (model): free text in, two fields out."""
    reply = model.chat([user(message)], system=EXTRACT_SYSTEM)
    try:
        return json.loads(reply.text)
    except json.JSONDecodeError:
        return {"order_id": None, "item": None}


def decide(world: HelplineWorld, order_id: str, item_word: str | None) -> dict:
    """Step 2 (code): apply the shop's policy. No model involved."""
    try:
        order = world.lookup_order(order_id)
    except ToolError:
        return {"decision": "need_info", "ask": f"your order number again; I could not find {order_id}"}
    items = [i for i in order["items"] if item_word and item_word in i["name"].lower()]
    if not items and len(order["items"]) == 1:
        items = order["items"]
    if len(items) != 1:
        return {"decision": "need_info", "ask": "which item on the order you want to return"}
    item = items[0]
    facts = {"order_id": order_id, "item": item["name"], "price": item["price"], "opened": item["opened"]}
    days = order["days_since_delivery"]
    if order["status"] != "delivered" or days is None:
        return {**facts, "decision": "declined", "why": f"the order is {order['status']}, not delivered"}
    if days > RETURN_WINDOW_DAYS:
        return {**facts, "decision": "declined", "why": f"it was delivered {days} days ago and the return window is {RETURN_WINDOW_DAYS} days"}
    amount = round(item["price"] * (1 - RESTOCKING_FEE), 2) if item["opened"] else item["price"]
    if amount > REFUND_LIMIT:
        return {**facts, "decision": "escalated", "amount": amount}
    return {**facts, "decision": "refunded", "amount": amount}


def act(world: HelplineWorld, facts: dict) -> dict:
    """Step 3 (code): carry out the decision."""
    if facts["decision"] == "refunded":
        reason = "opened return, 15% restocking fee" if facts["opened"] else "unopened return"
        done = world.issue_refund(facts["order_id"], facts["amount"], reason)
        return {**facts, "refund_id": done["refund_id"], "arrives_in_business_days": done["arrives_in_business_days"]}
    if facts["decision"] == "escalated":
        done = world.escalate_to_human(facts["order_id"], f"refund of ${facts['amount']:.2f} is over the ${REFUND_LIMIT:.0f} limit")
        return {**facts, "ticket": done["ticket"]}
    return facts


def write_reply(model, message: str, facts: dict) -> str:
    """Step 4 (model): facts in, a customer-ready message out."""
    prompt = f"Customer message: {message}\nOutcome: {json.dumps(facts)}"
    return model.chat([user(prompt)], system=REPLY_SYSTEM).text


def process_return(model, world: HelplineWorld, message: str) -> Outcome:
    counted = Counter(model)
    fields = extract(counted, message)
    if not fields.get("order_id"):
        facts = {"decision": "need_info", "ask": "your order number (it looks like A-1234)"}
    else:
        facts = act(world, decide(world, fields["order_id"], fields.get("item")))
    reply = write_reply(counted, message, facts)
    return Outcome(facts["decision"], reply, counted.calls, counted.tokens)


# --- the offline stand-in for a real model -----------------------------------

_ITEM_WORDS = ["speaker", "monitor", "headphones", "mouse pad", "mouse", "keyboard", "webcam", "microphone", "cable", "hub", "tablet", "charger"]


def scripted(messages: list[Message], system: str, tools: list[dict]) -> str:
    text = messages[-1]["content"]
    if system.startswith("Extract"):
        found = re.search(r"A-\d{4}", text)
        item = next((w for w in _ITEM_WORDS if w in text.lower()), None)
        return json.dumps({"order_id": found.group(0) if found else None, "item": item})
    facts = json.loads(text.split("Outcome: ", 1)[1])
    if facts["decision"] == "refunded":
        fee = " That is the price less the 15% restocking fee for opened items." if facts["opened"] else ""
        return f"I've refunded ${facts['amount']:.2f} for the {facts['item'].lower()} on order {facts['order_id']}.{fee} It will reach you within {facts['arrives_in_business_days']} business days."
    if facts["decision"] == "escalated":
        return f"Your return of the {facts['item'].lower()} is accepted. A refund of ${facts['amount']:.2f} needs sign-off from a colleague, so I've passed it on (ticket {facts['ticket']})."
    if facts["decision"] == "declined":
        return f"I'm sorry, I can't accept a return of the {facts['item'].lower()}: {facts['why']}."
    return f"I can help with that. Could you tell me {facts['ask']}?"


MESSAGES = [
    "I'd like to return the speaker from order A-1003. I've used it a few times.",
    "Please take back the monitor from A-1007, I haven't even opened the box.",
    "I want to return the headphones from order A-1006.",
    "I want to send back the keyboard I bought.",
]


def main() -> None:
    world = HelplineWorld()
    model = get_model(ScriptedModel(scripted))
    for message in MESSAGES:
        outcome = process_return(model, world, message)
        print(f"customer: {message}")
        print(f"decision: {outcome.decision}   (model calls: {outcome.model_calls}, tokens: {outcome.tokens})")
        print(f"reply:    {outcome.reply}\n")
    print("refunds issued:", [(r["order_id"], r["amount"]) for r in world.refunds])
    print("escalations:   ", [e["order_id"] for e in world.escalations])


if __name__ == "__main__":
    main()
