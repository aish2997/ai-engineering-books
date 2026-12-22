"""Working state kept outside the messages, so it survives when old messages are dropped.

Run from the code/ folder:  python -m ch06.run_scratchpad
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from agentkit import Step, run_agent
from common import Message, ScriptedModel, get_model
from worlds.helpline import SYSTEM_PROMPT, HelplineWorld

from .scripted import support_policy

TURNS = [
    "Hi, it's Omar. I'd like to return the HDMI cable from order A-1005. I've opened it.",
    "How long does express shipping take?",
    "Sorry, I lost track. Can you refund the cable from A-1005?",
]


@dataclass
class CaseState:
    """What this conversation has established and done. Updated by code, not by the model."""

    orders_seen: list[str] = field(default_factory=list)
    refunds: list[str] = field(default_factory=list)

    def record(self, step: Step) -> None:
        if step.is_error:
            return
        if step.call.name == "lookup_order" and step.call.args["order_id"] not in self.orders_seen:
            self.orders_seen.append(step.call.args["order_id"])
        if step.call.name == "issue_refund":
            result = json.loads(step.result)
            self.refunds.append(f"{result['order_id']}: ${result['amount']:.2f} ({result['reason']})")

    def render(self) -> str:
        return ("\n\nState of this conversation (maintained by the system):"
                f"\n- Orders looked up: {', '.join(self.orders_seen) or 'none'}"
                f"\n- Refunds issued in this conversation: {'; '.join(self.refunds) or 'none'}")


def converse(keep_last: int, use_state: bool) -> HelplineWorld:
    """Run the three turns, sending only the last `keep_last` messages of history each time."""
    world, state = HelplineWorld(), CaseState()
    model = get_model(ScriptedModel(support_policy))
    history: list[Message] = []
    for text in TURNS:
        system = SYSTEM_PROMPT + (state.render() if use_state else "")
        run = run_agent(model, world.tools(), text, system=system, messages=history[-keep_last:] if keep_last else [], on_step=state.record)
        history = run.messages if keep_last else []
    print(f"  agent, turn 3: {run.final}")
    print(f"  refunds in the shop's system: {[(r['order_id'], r['amount']) for r in world.refunds]}")
    return world


def main() -> None:
    print("full history, no state object")
    converse(keep_last=100, use_state=False)
    print("\nhistory cut to nothing before each turn, no state object")
    converse(keep_last=0, use_state=False)
    print("\nhistory cut to nothing before each turn, state object in the system prompt")
    converse(keep_last=0, use_state=True)
    state = CaseState(orders_seen=["A-1005"], refunds=["A-1005: $10.62 (opened item returned within 30 days, 15% restocking fee)"])
    print("\nwhat the state adds to the system prompt:" + state.render())


if __name__ == "__main__":
    main()
