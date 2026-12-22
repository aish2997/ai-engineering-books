"""What a person is given when they take a conversation over from the agent."""

from __future__ import annotations

from worlds.helpline import HelplineWorld

from .store import RunState


def build_handoff(state: RunState, world: HelplineWorld) -> str:
    """A summary a support agent can act on without re-reading everything, plus the full transcript."""
    calls = {tc.id: tc for m in state.messages for tc in m.get("tool_calls", [])}
    done, not_done = [], []
    for m in state.messages:
        if m["role"] != "tool":
            continue
        tc = calls[m["tool_call_id"]]
        args = ", ".join(f"{k}={v!r}" for k, v in tc.args.items() if k != "reason")
        (not_done if m.get("is_error") else done).append(f"{tc.name}({args})")
    orders = {tc.args["order_id"] for tc in calls.values() if "order_id" in tc.args}
    refunds = [r for r in world.refunds if r["order_id"] in orders]
    tickets = [e["ticket"] for e in world.escalations if e["order_id"] in orders]
    lines = [
        f"HAND-OFF {state.run_id}" + (f"  ticket {', '.join(tickets)}" if tickets else ""),
        f"  customer wrote      \"{state.task}\"",
        f"  agent completed     {'; '.join(done) or 'nothing'}",
        f"  asked for, NOT run  {'; '.join(not_done) or 'nothing'}",
        "  money moved         " + (", ".join(f"${r['amount']:.2f} on {r['order_id']}" for r in refunds) or "none"),
        f"  customer was told   {repr(state.final) if state.final else 'nothing yet'}",
        "  the agent will take no further action on this conversation",
        f"  full transcript     {len(state.messages)} messages in runs/{state.run_id}.json",
    ]
    return "\n".join(lines)
