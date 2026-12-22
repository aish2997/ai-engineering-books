"""Exercise 1: an approval nobody answers. Run from code/: python -m ch16.solutions.ex1_approval_timeout

When a request has waited too long, a timer job (not the model) opens a
ticket for the support team and resumes the run with a rejection that says
what happened, so the customer gets an honest answer instead of silence.
"""

from __future__ import annotations

from ch16 import scenarios as s
from ch16.agent import HelplineAgent
from ch16.approval import Decision
from ch16.demo import new_shop, show
from ch16.durability import RunState

TIMEOUT_HOURS = 24


def expire_approval(agent: HelplineAgent, run_id: str, waited_hours: float) -> RunState:
    """Call this from a scheduled job. `waited_hours` would come from a `requested_at` timestamp saved with the request."""
    state = agent.runs.load(run_id)
    if state.status != "waiting_approval" or waited_hours < TIMEOUT_HOURS:
        return state
    request = state.pending
    ticket = agent.world.escalate_to_human(request.order_id, f"refund of ${request.amount:.2f} waited {waited_hours:.0f}h with no reviewer")
    note = f"no reviewer was available within {TIMEOUT_HOURS} hours, so the case was passed to the support team as {ticket['ticket']}, who will contact the customer"
    return agent.resume(run_id, Decision("reject", by="approval-timer", note=note))


if __name__ == "__main__":
    shop = new_shop()
    agent = HelplineAgent(s.scripted(s.return_monitor), **shop)
    agent.start("run-sofia", s.SOFIA, s.MONITOR_MESSAGE)
    print("after 2 hours: ", expire_approval(agent, "run-sofia", waited_hours=2).status)
    state = expire_approval(agent, "run-sofia", waited_hours=25)
    print("after 25 hours:", state.status)
    show(state, start=len(state.messages) - 3)
    print(f"refunds: {shop['world'].refunds}")
    print(f"tickets: {shop['world'].escalations}")
