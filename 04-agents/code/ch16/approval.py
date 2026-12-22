"""The approval gate for refunds over $200: detect, pause, show a person, apply their decision.

The gate is code that runs between the model's request and the tool. The
model cannot reach the payment without passing it, whatever the prompt or
the conversation says.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from typing import Literal

from agentkit import ToolError
from ch16.tools import Desk, pay_refund, quote_refund
from common.llm import ToolCall
from worlds.helpline import REFUND_LIMIT


@dataclass
class ApprovalRequest:
    call_id: str
    customer: str
    order_id: str
    skus: list[str]
    reason: str  # the model's stated reason: a claim, not evidence
    amount: float
    breakdown: list[str]  # computed by code from the order: evidence


@dataclass
class Decision:
    action: Literal["approve", "reject"]
    by: str
    note: str = ""


def needs_approval(desk: Desk, tc: ToolCall) -> ApprovalRequest | None:
    """Return a request if this tool call must wait for a person, else None."""
    if tc.name != "refund_items":
        return None
    order_id, skus = tc.args.get("order_id"), tc.args.get("skus")
    if not isinstance(skus, list) or desk.payments.find(desk.key_for(desk.run_id, order_id, skus)):
        return None  # malformed (the tool will say so) or already paid (the tool will replay it)
    try:
        quote = quote_refund(replace(desk, audit=lambda kind, detail: None), order_id, skus)  # a silent trial run
    except ToolError:
        return None  # not allowed at all: let the tool refuse and tell the model why
    if quote.amount <= REFUND_LIMIT:
        return None
    return ApprovalRequest(tc.id, desk.customer, order_id, skus, str(tc.args.get("reason", "")), quote.amount, quote.lines)


def render_request(request: ApprovalRequest, earlier_contacts: str) -> str:
    """What the approver sees: the action, the evidence, and what happens on each choice."""
    return "\n".join([
        f"APPROVAL NEEDED: refund ${request.amount:.2f} to {request.customer} on order {request.order_id}",
        "Computed from the order record:",
        *[f"  {line}" for line in request.breakdown],
        f"Agent's stated reason (unverified): {request.reason}",
        "Customer history:",
        *[f"  {line}" for line in earlier_contacts.splitlines()],
        "approve: the refund is paid and the customer is told.  reject: nothing is paid and the customer is told your reason.",
    ])


def apply_decision(desk: Desk, request: ApprovalRequest, decision: Decision) -> tuple[str, bool]:
    """Carry out the person's decision. Returns the tool result the model will read, and whether it is an error."""
    desk.audit("approval", f"{decision.action} by {decision.by}: ${request.amount:.2f} on {request.order_id}. {decision.note}".strip())
    if decision.action == "approve":
        try:
            return json.dumps(pay_refund(desk, request.order_id, request.skus, request.reason, approved_by=decision.by)), False
        except ToolError as exc:  # for example, the order changed while the request waited
            return f"error: approved, but the refund could not be paid: {exc}", True
    return (
        f"error: a human reviewer rejected this refund. Their reason: {decision.note or 'none given'}. "
        "Nothing was paid. Do not retry. Tell the customer the decision and the reason."
    ), True
