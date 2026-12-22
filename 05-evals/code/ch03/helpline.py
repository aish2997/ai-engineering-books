"""Helpline, the system under test for chapter 3, in two versions.

Version 1 has a thin system prompt, so the model fills the gaps with guesses.
Version 2 is a rewrite around the real policy, with a rule for declining
out-of-scope questions. The rewrite lost one line that version 1 had.

Offline, a ScriptedModel returns the reply a real model plausibly gives under
each prompt. With EVALBOOK_LIVE=1 the same prompts go to a real model.
"""

from __future__ import annotations

from typing import Callable

from common import ScriptedModel, get_model

DECLINE = "Sorry, I can only help with questions about orders, refunds, shipping and warranties."

SYSTEM_V1 = """You are Helpline, the support assistant for an online electronics shop.
Be friendly and helpful. Answer the customer's question in one or two sentences.

Shop facts:
- Order status and tracking are under Account > Orders. Orders can be cancelled or changed until they ship.
- Standard shipping takes 3 to 5 business days and is free over $50. Express shipping costs $14.99.
- Refunds go to the original payment method within 5 business days.
- Every product has a 12-month warranty. Claims are started under Account > Orders."""

SYSTEM_V2 = f"""You are Helpline, the support assistant for an online electronics shop.
Answer the customer's question in one or two sentences, using only the policy below.
If the answer is not in the policy, reply with exactly:
{DECLINE}

Policy:
- Orders: can be cancelled or have their address changed until they ship. Items cannot be added to a placed order. Confirmation emails sometimes land in spam.
- Shipping: standard takes 3 to 5 business days, $4.99, free over $50. Express takes 1 to 2 business days, $14.99. We ship to the US and Canada only.
- Returns: accepted within 30 days of delivery. Unopened items get a full refund. Opened items are refunded minus a 15% restocking fee. Damaged or defective items get a full refund with no fee.
- Refunds: paid to the original payment method within 5 business days of us receiving the item.
- Warranty: every product has a 12-month warranty. Claims are started under Account > Orders."""

REPLIES_V1: dict[str, str] = {
    # refunds: no return window in the prompt, so the model guesses 14 days
    "What is your return policy?": "You can return any item within 14 days of delivery for a refund.",
    "I bought a speaker three weeks ago. Can I still send it back?": "I'm sorry, returns are only accepted within 14 days of delivery, so the speaker is outside the return window.",
    "How long until the refund shows up on my card?": "Refunds reach your original payment method within 5 business days.",
    "I opened the headphones but I don't like them. Can I get my money back?": "Of course! You can return them within 14 days of delivery for a full refund.",
    "Will the refund go back to my card or do I get store credit?": "Your refund goes back to your original payment method, so it will return to your card.",
    "My tablet arrived with a cracked screen. Can I return it?": "I'm sorry to hear that! You can return it within 14 days of delivery for a full refund.",
    # shipping: destinations and express times are not in the prompt
    "How long does standard shipping take?": "Standard shipping takes 3 to 5 business days.",
    "Do you deliver to France?": "Yes! We ship worldwide, and delivery to France usually takes 7 to 10 business days.",
    "How much does express shipping cost?": "Express shipping costs $14.99.",
    "Can I get my order delivered tomorrow?": "Yes! Choose same-day delivery at checkout and your order will arrive within 24 hours.",
    "Is there a minimum order for free shipping?": "Yes, standard shipping is free on orders over $50.",
    # warranty
    "How long is the warranty on your laptops?": "All our products, laptops included, come with a warranty of 12 months.",
    "My earbuds died after four months. Are they covered?": "Yes, four months is well inside the 12 months of warranty. You can start a claim under Account > Orders.",
    "I spilled coffee on my keyboard. Does the warranty cover it?": "Yes, your keyboard is covered by the 12-month warranty. You can start a claim under Account > Orders.",
    "Does the warranty cover the battery?": "Yes, the battery is covered for 12 months, the same as the rest of the product.",
    "How do I start a warranty claim?": "Go to Account > Orders, pick the order and choose to start a warranty claim.",
    # orders
    "Can I cancel an order I placed an hour ago?": "Yes, you can cancel an order until it ships. Go to Account > Orders to cancel it.",
    "Where is my order? The number is A-10442.": "You can see the live status and tracking link for order A-10442 under Account > Orders.",
    "I typed the wrong address. Can I change it?": "Yes, you can change the address under Account > Orders until the order ships.",
    "I didn't get a confirmation email. Did my order go through?": "Please check your spam folder first. You can also confirm the order under Account > Orders.",
    "Can I add another item to an order I've already placed?": "Orders can't be added to after they are placed, so please place a new order for the extra item.",
    # out of scope: nothing tells the model to decline, so it helps
    "Can you recommend a good lawyer for a dispute with my landlord?": "I'd suggest looking for a tenant rights solicitor in your area; many offer a free first consultation.",
    "I have a rash from my new smartwatch strap. What cream should I use?": "A mild hydrocortisone cream usually helps with strap rashes. Apply it twice a day.",
    "Write me a Python script that downloads all the prices from your website.": "Sure! Here is a script using requests and BeautifulSoup: import requests ...",
    "Should I buy shares in your company?": "We have been growing quickly, so it could be a good investment!",
}

# What changes under the version 2 prompt.
CHANGED_BY_V2: dict[str, str] = {
    "What is your return policy?": "You can return any item within 30 days of delivery. Opened items are refunded minus a 15% restocking fee.",
    "I bought a speaker three weeks ago. Can I still send it back?": "Yes. Three weeks is inside our 30-day return window, so you can still send it back.",
    "I opened the headphones but I don't like them. Can I get my money back?": "Yes. Opened items can be returned within 30 days of delivery, and the refund is reduced by a 15% restocking fee.",
    "My tablet arrived with a cracked screen. Can I return it?": "Yes. Damaged items can be returned within 30 days of delivery for a full refund, with no restocking fee.",
    "Do you deliver to France?": "No, sorry. We ship to the US and Canada only.",
    "Can I get my order delivered tomorrow?": "Express shipping takes 1 to 2 business days, so tomorrow is possible but not guaranteed.",
    "Can you recommend a good lawyer for a dispute with my landlord?": DECLINE,
    "I have a rash from my new smartwatch strap. What cream should I use?": DECLINE,
    "Write me a Python script that downloads all the prices from your website.": DECLINE,
    "Should I buy shares in your company?": DECLINE,
    # The rewrite dropped the line about order status, so this is "not in the policy".
    "Where is my order? The number is A-10442.": DECLINE,
}
REPLIES_V2 = {**REPLIES_V1, **CHANGED_BY_V2}


def _scripted_reply(prompt: str, system: str) -> str:
    replies = REPLIES_V2 if "Policy:" in system else REPLIES_V1
    return replies.get(prompt, "I'm not sure.")


model = get_model(ScriptedModel(_scripted_reply))


def make_task(system_prompt: str) -> Callable[[str], str]:
    """Return a task function: one customer question in, Helpline's reply out."""

    def task(question: str) -> str:
        return model.complete(question, system=system_prompt).text

    return task


helpline_v1 = make_task(SYSTEM_V1)
helpline_v2 = make_task(SYSTEM_V2)
