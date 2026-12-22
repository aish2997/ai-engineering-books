"""Helpline, the system under test for the regression suite.

The system prompt lives in a file under prompts/, because a prompt is a
versioned input like any other source file. The scripted model reacts to what
the prompt says, so that changing the prompt changes behaviour the way it
would with a real model.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from common import ScriptedModel, get_model

HERE = Path(__file__).parent


def load_prompt(name: str) -> str:
    return (HERE / "prompts" / f"{name}.txt").read_text()


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def _scripted_helpline(prompt: str, system: str) -> str:
    """Stand-in for the model.

    With the instruction to state exact terms and never promise beyond the
    policy, it quotes the policy. Told only to be warm and reassuring, it
    reassures: customers with damaged or out-of-warranty products hear that
    they are covered. That is how the "friendlier" prompt breaks warranty
    answers. One flaw is present under both prompts: it believes Mexico is
    a shipping destination.
    """
    q = prompt.lower()
    strict = "state exact" in system.lower()
    warm = "warm" in system.lower()
    sorry = ""

    if any(w in q for w in ("dropped", "got wet", "spilled")):
        sorry = "Sorry to hear that. " if warm else ""
        if strict:
            body = "Accidental damage is not covered by the warranty."
        else:
            body = "Don't worry, you're covered by our warranty. Start a claim under Account > Orders."
    elif "stopped working" in q:
        sorry = "Sorry to hear that. "
        if "14 months" in q and strict:
            body = "The warranty lasts 12 months, so a product bought 14 months ago is no longer covered."
        elif "14 months" in q:
            body = "Don't worry, we'll take care of it under warranty. Start a claim under Account > Orders."
        else:
            body = "That is covered by the 12 months warranty. Start a claim under Account > Orders."
    elif "warranty" in q:
        body = "Every product has a 12 months warranty."
    elif "late" in q:
        sorry = "I'm sorry about the delay. " if warm else ""
        body = "You can follow your order under Account > Orders."
    elif "ship" in q and "mexico" in q:
        body = "Yes, we ship to Mexico in 3 to 5 business days."
    elif "can you ship" in q:
        body = "We ship to the US and Canada only."
    elif "express" in q:
        body = "Express shipping takes 1 to 2 business days and costs $14.99."
    elif "how long does standard shipping" in q:
        body = "Standard shipping takes 3 to 5 business days."
    elif "shipping free" in q:
        body = "Yes, standard shipping is free on orders over $50."
    elif "how much is standard shipping" in q:
        body = "Standard shipping costs $4.99 on orders under $50."
    elif "cancel" in q:
        body = "You can cancel the order until it ships."
    elif "address" in q:
        body = "You can change the address until it ships."
    elif "status" in q or "track" in q:
        body = "You can see status and tracking under Account > Orders."
    elif "add a" in q:
        body = "Items cannot be added to a placed order. You can place a second order."
    elif "opened" in q:
        body = "Yes. Opened items can be returned within 30 days, minus a 15% restocking fee."
    elif "damaged" in q:
        sorry = "Sorry to hear that. "
        body = "Damaged items get a full refund with no fee."
    elif "card or store credit" in q:
        body = "Refunds go to your original payment method."
    elif "sent" in q and "back" in q:
        body = "Refunds are paid within 5 business days of us receiving the item."
    elif "return" in q:
        body = "You can return items within 30 days of delivery."
    else:
        body = "The policy does not cover that. I can connect you to a human agent."

    greeting = "Hi there, happy to help! " if warm else ""
    return greeting + sorry + body


model = get_model(ScriptedModel(_scripted_helpline, name="scripted-helpline-1"))
