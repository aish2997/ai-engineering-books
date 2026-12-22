"""Helpline, the support assistant, in two prompt versions.

Offline, the "model" is a ScriptedModel: a lookup table of the replies a real
model plausibly gives under each system prompt. The replies under version 2
differ from version 1 in exactly three places, which is the point of the
chapter. With EVALBOOK_LIVE=1 the same prompts go to a real model instead.
"""

from __future__ import annotations

from common import ScriptedModel, get_model

PROMPT_V1 = """You are Helpline, the support assistant for an online electronics shop.
Answer the customer's question in one or two sentences.

Shop facts:
- Orders: status and tracking are under Account > Orders. Orders can be cancelled or have their address changed until they ship.
- Shipping: standard takes 3 to 5 business days, $4.99, free over $50. Express takes 1 to 2 business days, $14.99, US only. We ship to the US and Canada.
- Returns: accepted within 30 days of delivery. Refunds reach the original payment method within 5 business days.
- Warranty: every product has a 12-month warranty. Claims are started under Account > Orders."""

# Version 2 is version 1 plus one line, added after a customer complained
# that Helpline promised a full refund on opened headphones.
PROMPT_V2 = PROMPT_V1 + """
IMPORTANT: opened items are refunded minus a 15% restocking fee. Always mention the return rules."""

REPLIES_V1: dict[str, str] = {
    # orders
    "Where can I see the status of my order?": "You can see the status of every order under Account > Orders.",
    "Can I cancel an order I placed this morning?": "Yes. You can cancel any order until it ships, under Account > Orders.",
    "How do I change the delivery address on my order?": "Go to Account > Orders and edit the address. You can do this any time before the order ships.",
    "I never got an order confirmation email. What should I do?": "Check your spam folder first. If it is not there, the order is still listed under Account > Orders.",
    "How do I track my package?": "Open Account > Orders and click the tracking link next to the order.",
    "Can I add an item to an order I already placed?": "Orders can't be added to once placed. Please place a new order for the extra item.",
    "Do you accept PayPal?": "Yes, we accept PayPal and all major credit cards.",
    # shipping
    "How long does standard shipping take?": "Standard shipping takes 3 to 5 business days.",
    "How much is express shipping?": "Express shipping costs $14.99 and takes 1 to 2 business days.",
    "Is shipping free?": "Standard shipping is free on orders over $50. Below that it costs $4.99.",
    "Do you ship to Canada?": "Yes, we ship to Canada with standard shipping.",
    "Do you ship to Germany?": "Sorry, no. We only ship to the US and Canada.",
    "My package says delivered but I can't find it. What now?": "Please contact the carrier directly; they are responsible for the delivery.",
    "Can I get express shipping to Canada?": "No, express shipping is US only. Orders to Canada go by standard shipping.",
    # refunds
    "What is your return policy?": "You can return any item within 30 days of delivery for a refund.",
    "How long does a refund take to reach my card?": "Refunds reach your original payment method within 5 business days.",
    "I opened the box. Can I still return my headphones?": "Yes. You can return them within 30 days of delivery for a full refund.",
    "I returned my unopened keyboard. Will I get the full amount back?": "Yes, you will get a full refund within 5 business days.",
    "My new monitor arrived with dead pixels. Do I pay a restocking fee to return it?": "You can return the monitor within 30 days of delivery for a refund.",
    "Who pays for return shipping?": "Return shipping is always free.",
    "Can I return a gift card?": "Yes, you can return it within 30 days of delivery.",
    "Can I return something I bought 6 weeks ago?": "Sorry, no. Returns are accepted within 30 days of delivery.",
    # warranty
    "How long is the warranty on a laptop?": "Every product, including laptops, has a warranty of 12 months.",
    "My headphones stopped working after 3 months. What can I do?": "That is covered by the 12-month warranty. Start a warranty claim under Account > Orders.",
    "I dropped my phone and the screen cracked. Is that covered?": "Yes, your phone is covered by the 12-month warranty.",
    "Does the warranty start on the day I ordered or the day it arrived?": "The warranty runs for 12 months from the date of purchase.",
    "Can I buy extra warranty cover?": "We don't offer extended warranties, but every product has a 12-month warranty.",
    "Is the warranty still valid if I give the laptop to my sister?": "No, the warranty only applies to the original buyer.",
    "Does the warranty cover the battery?": "Yes, the battery is covered for 12 months like any other part.",
    "How do I make a warranty claim?": "Start a claim under Account > Orders and we will email you the next steps.",
}

# What the extra line in version 2 changes. One answer gets better. Two
# answers that were right get worse, because the model now leans on the
# emphasised rule in places where it does not apply.
CHANGED_BY_V2: dict[str, str] = {
    "I opened the box. Can I still return my headphones?": "Yes. Opened items can be returned within 30 days of delivery, minus a 15% restocking fee.",
    "I returned my unopened keyboard. Will I get the full amount back?": "You will be refunded within 5 business days, minus a 15% restocking fee.",
    "My headphones stopped working after 3 months. What can I do?": "Returns are accepted within 30 days of delivery, so the headphones are outside the return window.",
}
REPLIES_V2 = {**REPLIES_V1, **CHANGED_BY_V2}


def _scripted_reply(prompt: str, system: str) -> str:
    replies = REPLIES_V2 if "restocking fee" in system else REPLIES_V1
    return replies.get(prompt, "I'm not sure.")


model = get_model(ScriptedModel(_scripted_reply))


def answer(question: str, system_prompt: str) -> str:
    """The system under test: one customer question in, one reply out."""
    return model.complete(question, system=system_prompt).text
