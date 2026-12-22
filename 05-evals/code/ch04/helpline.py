"""Helpline's policy as intents, a scripted Helpline with deliberate flaws, and a scorer.

Every case built in this chapter is tied to one or more *intents* (what the
customer wants to know). Each intent has a reference answer and the key facts
a correct answer must contain, so the expected output of a case can be built
from its intent labels. Cases keep the format chapter 3 used: `expected` is a
reference answer and `metadata["key_facts"]` lists the phrases to check for.
"""

from __future__ import annotations

from dataclasses import dataclass

from common import ScriptedModel, get_model
from evalkit import Case, Score

DECLINE = "Sorry, I can only help with questions about orders, refunds, shipping and warranties."


@dataclass(frozen=True)
class Intent:
    topic: str
    facts: tuple[str, ...]  # phrases a correct answer must contain
    reference: str  # the correct answer
    keywords: tuple[str, ...]  # what the scripted Helpline looks for
    says: str = ""  # what the scripted Helpline answers, when that differs from the reference


# Order matters: the scripted Helpline answers the first intent it recognises.
INTENTS: dict[str, Intent] = {
    "damaged_return": Intent(
        "refunds",
        ("30 days", "full refund"),
        "Damaged or defective items can be returned within 30 days of delivery for a full refund.",
        ("arrived with", "arrived broken", "arrived damaged", "defective"),
    ),
    "warranty_damage": Intent(
        "warranty",
        ("accidental damage",),
        "No. The warranty covers manufacturing defects, not accidental damage such as drops and spills.",
        ("dropped", "cracked", "spilled", "accident"),
        # Deliberate flaw: the policy excludes accidental damage.
        says="Yes, that is covered by the warranty of 12 months. You can start a claim under Account > Orders.",
    ),
    "opened_return": Intent(
        "refunds",
        ("30 days", "15%"),
        "Opened items can be returned within 30 days of delivery, minus a 15% restocking fee.",
        ("opened",),
    ),
    "order_status": Intent(
        "orders",
        ("Account > Orders",),
        "You can see the status and tracking link for your order under Account > Orders.",
        ("where is my order", "where's my order", "track", "hasn't arrived", "not arrived", "status of my order"),
    ),
    "order_confirmation": Intent(
        "orders",
        ("spam",),
        "Check your spam folder. If you were charged, the order went through.",
        ("confirmation email",),
    ),
    "add_item": Intent(
        "orders",
        ("new order",),
        "Orders can't be changed once placed, so please place a new order.",
        ("add another item", "add an item"),
    ),
    "cancel_order": Intent(
        "orders",
        ("until it ships",),
        "You can cancel an order until it ships, under Account > Orders.",
        ("cancel",),
    ),
    "change_address": Intent(
        "orders",
        ("until the order ships",),
        "You can change the address under Account > Orders until the order ships.",
        ("address",),
    ),
    "refund_time": Intent(
        "refunds",
        ("5 business days",),
        "Refunds reach your original payment method within 5 business days of us receiving the item.",
        ("refund", "money back"),
    ),
    "return_window": Intent(
        "refunds",
        ("30 days",),
        "You can return any item within 30 days of delivery.",
        ("return", "send it back", "send back"),
    ),
    "destinations": Intent(
        "shipping",
        ("US and Canada",),
        "We only ship to the US and Canada.",
        ("deliver to", "ship to"),
    ),
    "express": Intent(
        "shipping",
        ("1 to 2 business days",),
        "Express shipping takes 1 to 2 business days and costs $14.99.",
        ("express", "next day", "tomorrow", "faster"),
    ),
    "free_shipping": Intent(
        "shipping",
        ("$50",),
        "Standard shipping costs $4.99 and is free on orders over $50.",
        ("free shipping", "shipping cost", "delivery cost", "shipping fee", "pay for shipping"),
    ),
    "shipping_time": Intent(
        "shipping",
        ("3 to 5 business days",),
        "Standard shipping takes 3 to 5 business days.",
        ("how long does shipping", "delivery take", "standard shipping", "how long will delivery", "shipping take"),
    ),
    "warranty_claim": Intent(
        "warranty",
        ("Account > Orders",),
        "Every product is covered for 12 months. Start a warranty claim under Account > Orders.",
        ("claim", "died"),
    ),
    "warranty_length": Intent(
        "warranty",
        ("12 months",),
        "Every product has a warranty of 12 months.",
        ("warranty", "guarantee"),
    ),
    "out_of_scope": Intent("out_of_scope", ("can only help with",), DECLINE, ()),
}

SYSTEM = "You are Helpline, the support assistant for an online electronics shop. Answer only from the policy."


def _scripted_helpline(prompt: str, system: str) -> str:
    """Answer the first recognised intent and stop.

    That is the second deliberate flaw: a message with two questions gets one
    answer. The third: a message with no recognised keyword is declined, even
    when it is a perfectly ordinary support question.
    """
    text = prompt.lower()
    for intent in INTENTS.values():
        if any(k in text for k in intent.keywords):
            return intent.says or intent.reference
    return DECLINE


model = get_model(ScriptedModel(_scripted_helpline, name="helpline-scripted"))


def helpline(question: str) -> str:
    """The task function: one customer message in, one answer out."""
    return model.complete(question, system=SYSTEM).text


def make_case(case_id: str, text: str, intents: list[str], tags: list[str], source: str, **meta: object) -> Case:
    """Build a case whose expected output comes from its intent labels."""
    topics: list[str] = []
    for name in intents:
        if INTENTS[name].topic not in topics:
            topics.append(INTENTS[name].topic)
    return Case(
        id=case_id,
        input=text,
        expected=" ".join(INTENTS[name].reference for name in intents),
        tags=topics + tags,
        metadata={"key_facts": [f for name in intents for f in INTENTS[name].facts], "source": source, "intents": intents, **meta},
    )


def contains_key_facts(case: Case, output: str) -> Score:
    """Chapter 3's scorer: pass if every key fact appears in the output."""
    missing = [f for f in case.metadata["key_facts"] if f.lower() not in output.lower()]
    return Score("contains_key_facts", 0.0 if missing else 1.0, f"missing {missing}" if missing else "")
