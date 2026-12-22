"""Exercise 2: a rejected action that the model asks for again is refused by code, not sent to the reviewer twice.

The rule reads the audit trail: if a person has rejected a refund on this
order in this run, any further refund on that order in the run is refused.

Run from the code/ folder:  python -m ch12.solutions.ex2_no_reasking
"""

import shutil
from datetime import datetime
from typing import Sequence

from common import Message, ScriptedModel, ToolCall, call
from worlds.helpline import HelplineWorld

from .. import store
from ..gate import Gate, over_limit_per_order
from ..loop import Decision, decide, start

NOW = datetime(2026, 11, 2, 9, 14)


def stubborn(messages: Sequence[Message], system: str, tools: Sequence[dict]) -> object:
    """A model that, after a rejection, tries a slightly smaller refund, then gives up."""
    refunds = [m for m in messages if m["role"] == "tool" and m["name"] == "issue_refund"]
    used = sum(len(m.get("tool_calls", [])) for m in messages)
    if not any(m["role"] == "tool" for m in messages):
        return ToolCall("lookup_order", {"order_id": "A-1007"}, id=f"call_{used + 1}")
    if len(refunds) < 2:
        amount = 329.00 if not refunds else 319.00
        return ToolCall("issue_refund", {"order_id": "A-1007", "amount": amount, "reason": "return"}, id=f"call_{used + 1}")
    return "I'm sorry, I can't refund this order. A colleague has reviewed it."


def already_rejected(run_id: str):
    def rule(tc: ToolCall, world: HelplineWorld) -> str | None:
        if tc.name != "issue_refund":
            return None
        events = store.read_audit(run_id)
        rejected = {e["request"] for e in events if e["event"] == "decision_reject"}
        orders = {e["args"]["order_id"] for e in events if e["event"] == "approval_requested" and e["request"] in rejected}
        if tc.args["order_id"] in orders:
            return f"a reviewer already rejected a refund on {tc.args['order_id']} in this conversation"
        return None

    return rule


def main() -> None:
    shutil.rmtree(store.VAR, ignore_errors=True)
    gate = Gate("no re-asking", [over_limit_per_order], refusals=[already_rejected("run-0001")])
    model = ScriptedModel(stubborn)
    state = start("Refund the monitor on A-1007.", model, store.load_world(), gate, NOW)
    print(f"first attempt: {state.status}")
    state = decide("run-0001", Decision("reject", by="dana", note="Serial number does not match the order."), model, gate, NOW)
    print(f"after the rejection: {state.status}; requests sent to a person: "
          f"{sum(e['event'] == 'approval_requested' for e in store.read_audit())}")
    for m in state.messages:
        if m["role"] == "tool" and m["name"] == "issue_refund":
            print(f"   {m['content'][:120]}")
    print(f"final: {state.final}")
    shutil.rmtree(store.VAR, ignore_errors=True)


if __name__ == "__main__":
    main()
