"""Exercise 3: a different complaint, a different path through the same tools.

Sofia has two problems. Neither ends in a refund by the agent: one is outside
the return window, the other is over the $200 limit.

Run from the code/ folder:  python -m ch01.solutions.ex3_other_complaint
"""

from agentkit import print_run, run_agent
from common import Message, ScriptedModel, call, get_model
from worlds.helpline import SYSTEM_PROMPT, HelplineWorld

COMPLAINT = (
    "I'm fed up. The headphones I bought from you stopped charging after a few weeks, and I've decided "
    "I don't want the monitor either, it's still in its box. Sort it out. My email is sofia@example.com."
)

PLAN = [
    call("list_orders", customer_email="sofia@example.com"),
    call("lookup_order", order_id="A-1006"),
    call("lookup_order", order_id="A-1007"),
    call("get_policy", topic="warranty"),
    call("escalate_to_human", order_id="A-1006", reason="headphones stopped charging 43 days after delivery: outside the 30-day return window, possible warranty defect"),
    call("escalate_to_human", order_id="A-1007", reason="unopened monitor returned within 30 days; refund of $329.00 is over the $200 limit"),
]


def scripted(messages: list[Message], system: str, tools: list[dict]) -> object:
    done = sum(1 for m in messages if m["role"] == "tool")
    if done < len(PLAN):
        return PLAN[done]
    return (
        "I'm sorry about both. The headphones are past the 30-day return window, but a fault like this may be covered "
        "by the 12-month warranty, so I've passed it to a colleague (ticket ESC-001). The monitor can be returned; "
        "its $329.00 refund needs a colleague's approval, so I've passed that on too (ticket ESC-002)."
    )


def main() -> None:
    world = HelplineWorld()
    run = run_agent(get_model(ScriptedModel(scripted)), world.tools(), COMPLAINT, system=SYSTEM_PROMPT)
    print_run(run, width=110)
    print("refunds:", world.refunds, "| escalations:", [(e["ticket"], e["order_id"]) for e in world.escalations])


if __name__ == "__main__":
    main()
