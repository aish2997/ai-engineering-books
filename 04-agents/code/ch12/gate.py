"""The approval gate: which tool calls need a person, and what that person is shown.

A rule is a function `(tool call, world) -> reason or None`. A gate is a list
of rules. The rules read the shop's state themselves; they never trust what
the model says about the order.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Callable

from common import ToolCall
from worlds.helpline import (
    REFUND_LIMIT,
    RESTOCKING_FEE,
    RETURN_WINDOW_DAYS,
    HelplineWorld,
    days_since_delivery,
    order_total,
)

Rule = Callable[[ToolCall, HelplineWorld], str | None]


def refunded_so_far(world: HelplineWorld, order_id: str) -> float:
    return round(sum(r["amount"] for r in world.refunds if r["order_id"] == order_id), 2)


def policy_amount(order: dict[str, Any]) -> float:
    """What the written policy says this order is worth as a refund today."""
    days = days_since_delivery(order)
    if days is None or days > RETURN_WINDOW_DAYS:
        return 0.0
    return round(sum(i["price"] * (1 - RESTOCKING_FEE if i["opened"] else 1) for i in order["items"]), 2)


# --- rules ------------------------------------------------------------------


def over_limit_per_call(tc: ToolCall, world: HelplineWorld) -> str | None:
    """First attempt: look only at the amount in this one call."""
    if tc.name == "issue_refund" and float(tc.args["amount"]) > REFUND_LIMIT:
        return f"refund of ${float(tc.args['amount']):.2f} is over the ${REFUND_LIMIT:.0f} limit"
    return None


def over_limit_per_order(tc: ToolCall, world: HelplineWorld) -> str | None:
    """The policy is about money leaving on an order, so add up what has already left."""
    if tc.name != "issue_refund":
        return None
    amount, already = float(tc.args["amount"]), refunded_so_far(world, tc.args["order_id"])
    if already + amount > REFUND_LIMIT:
        so_far = f" (${already:.2f} already refunded)" if already else ""
        return f"refunds on {tc.args['order_id']} would total ${already + amount:.2f}{so_far}, over the ${REFUND_LIMIT:.0f} limit"
    return None


def outside_return_policy(tc: ToolCall, world: HelplineWorld) -> str | None:
    if tc.name != "issue_refund" or tc.args["order_id"] not in world.orders:
        return None
    order = world.orders[tc.args["order_id"]]
    days = days_since_delivery(order)
    if days is None:
        return f"order is '{order['status']}', not delivered"
    if days > RETURN_WINDOW_DAYS:
        return f"delivered {days} days ago, outside the {RETURN_WINDOW_DAYS}-day return window"
    return None


def above_policy_amount(tc: ToolCall, world: HelplineWorld) -> str | None:
    """Arithmetic that code can check needs no person: refuse it and tell the model the right figure."""
    if tc.name != "issue_refund" or tc.args["order_id"] not in world.orders:
        return None
    order = world.orders[tc.args["order_id"]]
    allowed = round(policy_amount(order) - refunded_so_far(world, order["id"]), 2)
    days = days_since_delivery(order)
    if days is not None and days <= RETURN_WINDOW_DAYS and float(tc.args["amount"]) > allowed:
        return f"the most the return policy allows on {order['id']} is ${allowed:.2f} (opened items carry a {RESTOCKING_FEE:.0%} fee)"
    return None


def _apply(rules: list[Rule], tc: ToolCall, world: HelplineWorld) -> list[str]:
    reasons = []
    for rule in rules:
        try:
            reason = rule(tc, world)
        except Exception as exc:  # fail closed: a rule that cannot decide counts as a reason
            reason = f"rule {rule.__name__} could not evaluate this call ({type(exc).__name__})"
        if reason:
            reasons.append(reason)
    return reasons


@dataclass
class Gate:
    name: str
    rules: list[Rule]  # any reason here: pause and ask a person
    refusals: list[Rule] = field(default_factory=list)  # any reason here: do not run, do not ask, tell the model

    def check(self, tc: ToolCall, world: HelplineWorld) -> list[str]:
        """Reasons this call needs a person. An empty list means it may run."""
        return _apply(self.rules, tc, world)

    def refuse(self, tc: ToolCall, world: HelplineWorld) -> list[str]:
        """Reasons this call is refused outright."""
        return _apply(self.refusals, tc, world)


NO_GATE = Gate("no gate", [])
PER_CALL = Gate("per-call limit", [over_limit_per_call])
PER_ORDER = Gate("per-order limit + return policy", [over_limit_per_order, outside_return_policy])
TUNED = Gate("tuned", [over_limit_per_order, outside_return_policy], refusals=[above_policy_amount])


# --- what the approver sees -------------------------------------------------


def build_request(run_id: str, task: str, tc: ToolCall, reasons: list[str], world: HelplineWorld,
                  now: datetime, ttl_hours: int = 24) -> dict[str, Any]:
    """The approval request: the action, why a person is asked, the evidence and the alternative.

    The evidence comes from the shop's records, looked up here, not from the
    model's account of them.
    """
    request: dict[str, Any] = {
        "request_id": f"{run_id}/{tc.id}",
        "run_id": run_id,
        "created_at": now.isoformat(timespec="minutes"),
        "expires_at": (now + timedelta(hours=ttl_hours)).isoformat(timespec="minutes"),
        "action": {"tool": tc.name, "args": tc.args},
        "why_asked": reasons,
        "customer_message": task,
        "agent_reason": tc.args.get("reason", ""),
        "if_rejected": "No money moves. The agent is told why and must tell the customer or choose another action.",
    }
    order = world.orders.get(tc.args.get("order_id", ""))
    if order:
        request["evidence"] = {
            "order": order["id"], "customer": order["customer"], "status": order["status"],
            "delivered_on": order["delivered_on"], "days_since_delivery": days_since_delivery(order),
            "items": [f"{i['name']} ${i['price']:.2f} ({'opened' if i['opened'] else 'unopened'})" for i in order["items"]],
            "order_total": order_total(order),
            "already_refunded": refunded_so_far(world, order["id"]),
            "refund_under_written_policy": policy_amount(order),
        }
    return request


def format_request(request: dict[str, Any]) -> str:
    action, ev = request["action"], request.get("evidence", {})
    args = ", ".join(f"{k}={v!r}" for k, v in action["args"].items())
    lines = [
        f"APPROVAL NEEDED  {request['request_id']}   (expires {request['expires_at']})",
        f"  action      {action['tool']}({args})",
        *[f"  why asked   {r}" for r in request["why_asked"]],
        f"  customer    \"{request['customer_message']}\"",
    ]
    if ev:
        lines += [
            f"  order       {ev['order']}  {ev['customer']}  status {ev['status']}, " + (
                f"delivered {ev['delivered_on']} ({ev['days_since_delivery']} days ago)" if ev["delivered_on"] else "not delivered"),
            *[f"  item        {item}" for item in ev["items"]],
            f"  money       order total ${ev['order_total']:.2f}, already refunded ${ev['already_refunded']:.2f}, "
            f"written policy allows ${ev['refund_under_written_policy']:.2f}",
        ]
    lines += [f"  if rejected {request['if_rejected']}", "  choose      approve | edit <field>=<value> | reject <reason>"]
    return "\n".join(lines)
