"""The scripted Helpline refund agent used throughout chapter 10.

The policy reads only the message list, never its own memory, so it picks up
correctly from any restored conversation, as a real model would: the API is
stateless and the messages are all it knows.
"""

from __future__ import annotations

from typing import Sequence

from common import Message, ScriptedModel, call, get_model
from common.llm import Model, Response, ToolSpec

TICKET = "T-5001"
TASK = "I'd like to return the webcam from order A-1008. I have opened it."
REFUND = call("issue_refund", order_id="A-1008", amount=50.15, reason="opened webcam returned within 30 days, 15% restocking fee")


BIG_TASK = "I'd like to return the monitor from order A-1007. The box is still sealed."
BIG_REFUND = call("issue_refund", order_id="A-1007", amount=329.00, reason="unopened monitor returned within 30 days")


def policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> Response:
    if "A-1007" in messages[0]["content"]:
        return monitor_policy(messages)
    results = [m for m in messages if m["role"] == "tool"]
    if not results:
        return call("lookup_order", order_id="A-1008")
    last = results[-1]
    if last["name"] == "lookup_order":
        return REFUND  # $59.00 webcam, opened: 59.00 * 0.85 = 50.15
    if last.get("is_error") and "timed out" in last["content"]:
        return REFUND  # the model retries a timeout by asking again
    if last.get("is_error"):
        return "I couldn't complete the refund, so I've passed your case to a colleague."
    return "I've refunded $50.15 for the webcam ($59.00 less the 15% restocking fee). It will arrive within 5 business days."


def monitor_policy(messages: Sequence[Message]) -> Response:
    """The $329 monitor. This agent asks for the refund and relies on the harness to hold it for approval."""
    results = [m for m in messages if m["role"] == "tool"]
    if not results:
        return call("lookup_order", order_id="A-1007")
    last = results[-1]
    if last["name"] == "lookup_order":
        return BIG_REFUND
    if last["name"] == "issue_refund" and last.get("is_error"):
        return call("escalate_to_human", order_id="A-1007", reason="refund of $329.00 was not approved in time")
    if last["name"] == "escalate_to_human":
        return "Your refund of $329.00 needs a colleague's approval. I've passed it on (ticket ESC-001) and they will email you."
    return "Your refund of $329.00 for the monitor has been approved and paid. It will arrive within 5 business days."


def refund_model() -> Model:
    return get_model(ScriptedModel(policy))
