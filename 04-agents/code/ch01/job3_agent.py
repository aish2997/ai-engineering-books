"""Job 3: handle an open-ended complaint with an agent.

Here the model chooses each step. The loop that runs its tool calls is
`agentkit.run_agent`, used as a black box; chapter 2 builds it.

Run from the code/ folder:  python -m ch01.job3_agent
"""

from agentkit import Run, print_run, run_agent
from common import Message, ScriptedModel, call, get_model
from worlds.helpline import SYSTEM_PROMPT, HelplineWorld

COMPLAINT = (
    "I'm really not happy. The webcam you sent me is blurry and I don't want it any more; "
    "yes, I've opened it. And I've moved since I ordered the keyboard, which you still haven't "
    "shipped, so that has to go to 5 Lake Street, Boulder, CO instead. My account email is lin@example.com."
)
STANDARD_RETURN = "I'd like to return the speaker from order A-1003. I've used it a few times."


def scripted(messages: list[Message], system: str, tools: list[dict]) -> object:
    """A scripted agent. It picks the next step from what it has seen so far,
    which is what a real model does, minus the judgement."""
    task = next(m["content"] for m in messages if m["role"] == "user")
    done = [m["name"] for m in messages if m["role"] == "tool"]
    if "A-1003" in task:  # the standard return
        if not done:
            return call("lookup_order", order_id="A-1003")
        if done == ["lookup_order"]:
            return call("get_policy", topic="returns")
        if done[-1] == "get_policy":
            return call("issue_refund", order_id="A-1003", amount=58.23, reason="opened return, 15% restocking fee")
        return "I've refunded $58.23 for the speaker: its $68.50 price less the 15% restocking fee for opened items. It will reach you within 5 business days."
    plan = [  # the complaint
        call("list_orders", customer_email="lin@example.com"),
        call("lookup_order", order_id="A-1008"),
        call("lookup_order", order_id="A-1004"),
        call("get_policy", topic="returns"),
        call("issue_refund", order_id="A-1008", amount=50.15, reason="opened webcam returned within 30 days, 15% restocking fee"),
        call("update_address", order_id="A-1004", address="5 Lake Street, Boulder, CO"),
    ]
    if len(done) < len(plan):
        return plan[len(done)]
    return (
        "I'm sorry about the webcam. I've refunded $50.15 for it: the $59.00 price less the 15% restocking fee "
        "for opened items; it will reach you within 5 business days. Your keyboard order A-1004 has not shipped yet, "
        "so I've changed its delivery address to 5 Lake Street, Boulder, CO."
    )


def handle(model, world: HelplineWorld, message: str) -> Run:
    return run_agent(model, world.tools(), message, system=SYSTEM_PROMPT)


def main() -> None:
    world = HelplineWorld()
    run = handle(get_model(ScriptedModel(scripted)), world, COMPLAINT)
    print_run(run, width=110)
    print()
    print("refunds issued: ", [(r["order_id"], r["amount"]) for r in world.refunds])
    print("A-1004 address: ", world.orders["A-1004"]["address"])


if __name__ == "__main__":
    main()
