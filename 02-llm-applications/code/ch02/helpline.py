"""Helpline's prompt pieces and the scripted model used throughout chapter 2.

The scripted model stands in for a real one so that every example runs
offline and prints the same thing each time. Its replies are written to
behave the way a real model does in each situation:

* with no system prompt it does not know which shop it works for, so it gives
  a generic answer with typical-sounding numbers;
* with the policy in the system prompt it answers from the policy;
* it can only use what is in the request, so a follow-up question sent
  without the earlier turns makes no sense to it.
"""

from __future__ import annotations

from typing import Sequence

from common import Message, ScriptedModel, ToolSpec, get_model

POLICY = """\
- Returns: within 30 days of delivery. Opened items have a 15% restocking fee; unopened items are refunded in full.
- Refunds: arrive within 5 business days. Refunds over $200 need a human agent's approval.
- Standard shipping: 3-5 business days, $4.99, free on orders over $50.
- Express shipping: 1-2 business days, $14.99.
- We ship to the US and Canada only.
- Warranty: 12 months against defects. Accidental damage is not covered.
- Orders can be cancelled or re-addressed only while their status is "processing".
- Customers see order status under Account > Orders. Prices are in US dollars."""

SYSTEM = f"""\
You are Helpline, the support assistant for an online electronics shop.
Answer the customer's question using only the shop policy below.
If the policy does not cover the question, say so and offer to connect a human agent.
Keep answers to one or two sentences.

Shop policy:
{POLICY}"""

GENERIC_SHIPPING = (
    "Shipping times depend on the retailer and where you live. Most online shops deliver "
    "standard orders within 5-7 business days, and many offer free shipping on orders over $35. "
    "Check the shop's shipping page or your order confirmation email for the exact estimate."
)
POLICY_SHIPPING = "Standard shipping takes 3-5 business days and costs $4.99; it is free on orders over $50."
POLICY_EXPRESS = "Express shipping takes 1-2 business days and costs $14.99."
POLICY_CANADA = "Yes. We ship to the US and Canada only."
LOST = "I'm not sure what you're referring to. Could you tell me a bit more about what you'd like to know?"
LONG_RETURNS = (
    "You can return any item within 30 days of delivery. If the item is unopened you get a full refund. "
    "If it has been opened, a 15% restocking fee is deducted from the refund. Once we receive the item, "
    "the refund arrives within 5 business days. Refunds over $200 need approval from a human agent "
    "before they are paid."
)


def _policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> str:
    latest = str(messages[-1]["content"]).lower()
    earlier = " ".join(str(m["content"]) for m in messages[:-1]).lower()
    knows_policy = "shop policy" in system.lower()

    if "return" in latest:
        return LONG_RETURNS if knows_policy else "Return policies vary by retailer; most allow returns within 14-30 days."
    if "express" in latest:
        # "And express?" only means something if the shipping question is in the request.
        if "shipping" in latest or "shipping" in earlier:
            return POLICY_EXPRESS if knows_policy else "Express options usually arrive in 1-3 business days."
        return LOST
    if "canada" in latest:
        if "shipping" in latest or "shipping" in earlier:
            return POLICY_CANADA if knows_policy else "Many retailers ship to Canada, often at a higher rate."
        return LOST
    if "shipping" in latest:
        return POLICY_SHIPPING if knows_policy else GENERIC_SHIPPING
    return "I can help with orders, shipping, returns and warranties. What would you like to know?"


def scripted_helpline() -> ScriptedModel:
    return ScriptedModel(_policy, name="scripted-helpline")


def helpline_model():
    """The scripted model, or a live one when AIBOOK_LIVE=1."""
    return get_model(scripted_helpline())
