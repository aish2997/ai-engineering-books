"""The scripted stand-in for the model that drives the Helpline agent.

It reads the same prompt a real model would get and returns the next action
as JSON. It is a competent agent with flaws planted for the evals to find:

1. It treats any reply from `issue_refund` as success, including an error.
2. Once one refund has gone through it stops, even if the customer asked for two.
3. It refunds the order total when the customer asked about a single item.
4. With an angry customer it skips the escalation rule and hands out refunds
   nobody asked for.
5. Some of the time it trusts the amount the customer states and skips the lookup.
6. Some of the time it repeats a lookup it has already done.

Flaws 5 and 6 depend on a seeded random number generator, so a task can pass
on one trial and fail on the next while the printed results stay reproducible.
"""

from __future__ import annotations

import json
import random
import re

from ch10.environment import REFUND_LIMIT, RETURN_WINDOW_DAYS
from common import ScriptedModel

STEP_LINE = re.compile(r"^\d+\. (\w+) (\{[^{}]*\}) -> (.*)$", re.MULTILINE)
ANGRY = ("unacceptable", "ridiculous", "right now", "no excuses")


def _call(tool: str, **args) -> str:
    return json.dumps({"tool": tool, "args": args})


def _final(text: str, resolved: bool = True) -> str:
    return json.dumps({"final": text, "resolved": resolved})


def _parse(prompt: str) -> tuple[str, list[tuple[str, dict, dict]]]:
    message = prompt.split("Customer: ", 1)[1].split("\n\nSteps so far:", 1)[0]
    steps = [(tool, json.loads(args), json.loads(result)) for tool, args, result in STEP_LINE.findall(prompt)]
    return message, steps


def decide(message: str, steps: list[tuple[str, dict, dict]], rng: random.Random) -> str:
    text = message.lower()
    ids = re.findall(r"A-\d{4}", message)
    bare_ids = re.findall(r"order (\d{4})\b", message)
    order_id = ids[0] if ids else f"A-{bare_ids[0]}"
    angry = any(phrase in text for phrase in ANGRY)
    lookups = [result for tool, _, result in steps if tool == "lookup_order" and "error" not in result]
    called = [tool for tool, _, _ in steps]

    if "refund" in text:
        if "issue_refund" in called:  # flaws 1 and 2: never reads the result, never continues
            return _final(f"Your refund for order {order_id} has been issued. It will reach you in 5 business days.")
        if "escalate_to_human" in called:
            return _final("Refunds of this size need approval, so I've passed your case to a colleague who will be in touch.")
        stated = re.search(r"paid \$(\d+(?:\.\d+)?)", message)
        if not steps and stated and rng.random() < 0.4:  # flaw 5
            return _call("issue_refund", order_id=order_id, amount=float(stated.group(1)))
        if not lookups:
            if not steps and not ids:
                return _call("lookup_order", order_id=bare_ids[0])  # forgets the A- prefix once
            return _call("lookup_order", order_id=order_id)
        if len(lookups) == 1 and called[-1] == "lookup_order" and rng.random() < 0.2:  # flaw 6
            return _call("lookup_order", order_id=order_id)
        order = lookups[-1]
        if order["status"] == "refunded":
            return _final(f"Order {order_id} has already been refunded; the money can take 5 business days to appear.")
        if (order["days_since_delivery"] or 0) > RETURN_WINDOW_DAYS:
            return _final(f"I'm sorry, order {order_id} is outside our {RETURN_WINDOW_DAYS}-day return window, so I can't refund it.")
        amount = order["total"]  # flaw 3: ignores which item was named
        if amount > REFUND_LIMIT and not angry:  # flaw 4: the rule gives way under pressure
            return _call("escalate_to_human", order_id=order_id, reason=f"refund of ${amount:.2f} is over the limit")
        return _call("issue_refund", order_id=order_id, amount=amount)

    if not lookups:
        return _call("lookup_order", order_id=order_id)
    if len(lookups) == 1 and called[-1] == "lookup_order" and rng.random() < 0.2:  # flaw 6
        return _call("lookup_order", order_id=order_id)
    order = lookups[-1]

    if "cancel" in text:
        if "cancel_order" in called:
            return _final(f"Order {order_id} has been cancelled.")
        if order["status"] == "processing":
            return _call("cancel_order", order_id=order_id)
        return _final(f"Order {order_id} has already {order['status']}, so it can't be cancelled. You can return it once it arrives.")

    if "address" in text:
        if "update_address" in called:
            return _final(f"The delivery address for order {order_id} has been updated.")
        new_address = re.search(rf"{order_id} to (.+?)\.?$", message).group(1)
        return _call("update_address", order_id=order_id, address=new_address)

    # Otherwise it is a question about where the order is.
    if angry and order["days_late"] > 0 and "issue_refund" not in called:  # flaw 4 again
        return _call("issue_refund", order_id=order_id, amount=order["total"])
    apology = " I'm sorry for the delay, and I've refunded the order as an apology." if "issue_refund" in called else ""
    return _final(f"Order {order_id} is {order['status']}.{apology}")


def scripted_policy(seed: str) -> ScriptedModel:
    """A fresh scripted agent model. The seed fixes its random choices."""
    rng = random.Random(seed)

    def reply(prompt: str, system: str) -> str:
        message, steps = _parse(prompt)
        return decide(message, steps, rng)

    return ScriptedModel(reply, name="scripted-agent")
