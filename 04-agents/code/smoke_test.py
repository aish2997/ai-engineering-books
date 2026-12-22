"""Run with `python smoke_test.py` from the code/ folder to check the setup."""
from agentkit import print_run, run_agent
from common import Message, ScriptedModel, call, get_model
from worlds.helpline import SYSTEM_PROMPT, HelplineWorld


def policy(messages: list[Message], system: str, tools: list[dict]) -> object:
    """A scripted Helpline agent: look the order up, refund it, then answer."""
    results = [m for m in messages if m["role"] == "tool"]
    if not results:
        return call("lookup_order", order_id="A-1001")
    if len(results) == 1:
        return call("issue_refund", order_id="A-1001", amount=29.99, reason="unopened return within 30 days")
    return "I've refunded $29.99 for the wireless mouse. It will arrive within 5 business days."


world = HelplineWorld()
model = get_model(ScriptedModel(policy))
run = run_agent(model, world.tools(), "I'd like to return the mouse from order A-1001. It's unopened.", system=SYSTEM_PROMPT)
print_run(run)
assert world.refunds == [{"refund_id": "R-0001", "order_id": "A-1001", "amount": 29.99, "reason": "unopened return within 30 days"}]
print("ok")
