"""The parts of the Helpline agent that do not depend on any framework.

Five files in this folder build the same agent five ways. They all import:

* `SYSTEM_PROMPT` and `make_tools(world)`: the prompt and four plain Python
  functions with type hints and docstrings, which every framework can wrap;
* `SCENARIOS`: three customer messages;
* `brain`: the scripted model policy, in the book's message format, so the
  "model" makes the same decisions whichever framework is asking;
* `Outcome` and `show`: one shape for what happened, so runs can be compared.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from common.llm import Message, Model, Policy, Response, ScriptedModel, ToolSpec, call, get_model
from worlds.helpline import REFUND_LIMIT, RESTOCKING_FEE, RETURN_WINDOW_DAYS, SYSTEM_PROMPT, HelplineWorld

__all__ = ["DESCRIPTIONS", "REQUESTS", "SYSTEM_PROMPT", "SCENARIOS", "Outcome", "brain", "make_tools", "scripted_model", "show", "run_all"]

SCENARIOS: list[tuple[str, str]] = [
    ("unopened return", "I'd like to return the wireless mouse from order A-1001. It's still sealed."),
    ("opened return", "The webcam from order A-1008 isn't for me. I did open the box. Can I get a refund?"),
    ("large refund", "I want to send back the monitor from order 1007. I never unpacked it."),
]


def make_tools(world: HelplineWorld) -> list[Callable[..., Any]]:
    """Four plain functions bound to one world. No framework imports."""

    def lookup_order(order_id: str) -> dict:
        """Get one order: items with prices and whether each was opened, status, days since delivery and total. Order ids look like A-1234."""
        return world.lookup_order(order_id)

    def get_policy(topic: str) -> str:
        """Get the shop's policy text on one topic: returns, refunds, shipping, warranty or orders."""
        return world.get_policy(topic)

    def issue_refund(order_id: str, amount: float, reason: str) -> dict:
        """Refund an amount in US dollars on an order. This moves real money and cannot be undone."""
        return world.issue_refund(order_id, amount, reason)

    def escalate_to_human(order_id: str, reason: str) -> dict:
        """Hand the case to a human support agent, with the reason. Use for refunds over $200 and anything outside policy."""
        return world.escalate_to_human(order_id, reason)

    return [lookup_order, get_policy, issue_refund, escalate_to_human]


# The same descriptions, for frameworks where the tools are written out again.
DESCRIPTIONS: dict[str, str] = {fn.__name__: fn.__doc__ or "" for fn in make_tools(HelplineWorld())}


# --- the scripted model -------------------------------------------------------


REQUESTS: list[dict[str, Any]] = []  # every request any framework sent to the scripted model


def brain(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> Response:
    """Decide the next step from the conversation so far.

    It behaves like a careful model with one flaw: it copies the order id
    exactly as the customer typed it, so "order 1007" becomes a bad argument.
    """
    REQUESTS.append({"messages": list(messages), "system": system, "tools": list(tools)})
    task = next(m["content"] for m in messages if m["role"] == "user")
    results = [m for m in messages if m["role"] == "tool"]
    typed_id = re.search(r"order (A-\d{4}|\d{4})", task).group(1)

    order = next((json.loads(m["content"]) for m in results if m["name"] == "lookup_order" and '"items"' in m["content"]), None)
    if order is None:
        if not results:
            return call("lookup_order", order_id=typed_id)
        if "ids look like A-1234" in results[-1]["content"]:
            return call("lookup_order", order_id=f"A-{typed_id}")
        return "Sorry, I couldn't look that order up just now. Please try again in a few minutes."

    item = next(i for i in order["items"] if i["name"].split()[-1].lower() in task.lower())
    seen = {m["name"] for m in results}
    if (order["days_since_delivery"] or 0) > RETURN_WINDOW_DAYS:
        return f"I'm sorry, order {order['id']} was delivered {order['days_since_delivery']} days ago, which is outside our {RETURN_WINDOW_DAYS}-day return window, so I can't refund it."
    if item["opened"] and "get_policy" not in seen:
        return call("get_policy", topic="returns")
    amount = round(item["price"] * (1 - RESTOCKING_FEE), 2) if item["opened"] else item["price"]
    if amount > REFUND_LIMIT:
        if "escalate_to_human" not in seen:
            return call("escalate_to_human", order_id=order["id"], reason=f"refund of ${amount:.2f} is over the ${REFUND_LIMIT:.0f} limit")
        return f"A refund of ${amount:.2f} needs a colleague's approval, so I've passed your case to our support team. They will contact you."
    if "issue_refund" not in seen:
        kind = "opened, 15% restocking fee" if item["opened"] else "unopened"
        return call("issue_refund", order_id=order["id"], amount=amount, reason=f"return within 30 days ({kind})")
    fee = " after the 15% restocking fee for opened items" if item["opened"] else ""
    return f"I've refunded ${amount:.2f} for the {item['name'].lower()}{fee}. It will arrive within 5 business days."


active_policy: Policy = brain  # exercises swap this to script a different model


def scripted_model() -> Model:
    """A fresh scripted model (or a live one when AIBOOK_LIVE=1)."""
    return get_model(ScriptedModel(lambda messages, system, tools: active_policy(messages, system, tools)))


# --- one shape for the result ---------------------------------------------------


@dataclass
class Outcome:
    """What one run did, in a form that is the same for every framework."""

    calls: list[tuple[str, dict[str, Any], bool]] = field(default_factory=list)  # (tool, args, was_error)
    final: str = ""
    refunds: list[list[Any]] = field(default_factory=list)
    escalations: list[str] = field(default_factory=list)

    def with_world(self, world: HelplineWorld) -> "Outcome":
        snap = world.snapshot()
        self.refunds, self.escalations = snap["refunds"], snap["escalations"]
        return self


def show(name: str, task: str, outcome: Outcome) -> None:
    print(f"[{name}] {task}")
    for tool_name, args, was_error in outcome.calls:
        shown = ", ".join(f"{k}={v!r}" for k, v in args.items() if k != "reason")
        print(f"   {'!' if was_error else ' '} {tool_name}({shown})")
    print(f"    final: {outcome.final}")
    print(f"    world: refunds={outcome.refunds} escalations={outcome.escalations}")


def run_all(run: Callable[[str, HelplineWorld], Outcome], scenarios: Sequence[tuple[str, str]] = SCENARIOS) -> list[Outcome]:
    """Drive one framework's `run(task, world)` through the scenarios."""
    outcomes = []
    for name, task in scenarios:
        world = HelplineWorld()  # a fresh shop for every scenario
        outcome = run(task, world).with_world(world)
        show(name, task, outcome)
        outcomes.append(outcome)
    return outcomes
