"""Unit tests for the loop, with a scripted model.

Run from the code/ folder:  python -m pytest ch02 -q
"""

from agentkit import run_agent
from ch02.checks import refund_problems
from common import ScriptedModel, call
from worlds.helpline import SYSTEM_PROMPT, HelplineWorld


def test_where_is_my_order_reads_and_changes_nothing():
    world = HelplineWorld()
    before = world.snapshot()
    model = ScriptedModel.replay([call("lookup_order", order_id="A-1002"), "It has shipped."])
    run = run_agent(model, world.tools(), "Where is my order A-1002?", system=SYSTEM_PROMPT)
    assert run.tool_names() == ["lookup_order"]
    assert run.stop_reason == "final" and run.final == "It has shipped."
    assert run.model_calls == 2
    assert world.snapshot() == before


def test_return_refunds_the_item_price():
    world = HelplineWorld()
    model = ScriptedModel.replay([
        [call("lookup_order", order_id="A-1001"), call("get_policy", topic="returns")],
        call("issue_refund", order_id="A-1001", amount=29.99, reason="unopened return"),
        "Refunded $29.99.",
    ])
    run = run_agent(model, world.tools(), "Return the mouse from A-1001, unopened.", system=SYSTEM_PROMPT)
    assert run.tool_names() == ["lookup_order", "get_policy", "issue_refund"]
    assert [(r["order_id"], r["amount"]) for r in world.refunds] == [("A-1001", 29.99)]
    assert refund_problems(world) == []


def test_tool_error_goes_back_to_the_model():
    world = HelplineWorld()
    model = ScriptedModel.replay([
        call("lookup_order", order_id="1002"),
        call("lookup_order", order_id="A-1002"),
        "It has shipped.",
    ])
    run = run_agent(model, world.tools(), "Where is my order 1002?")
    assert [s.is_error for s in run.steps] == [True, False]
    # What the model was sent on its second call ends with the error text.
    seen = model.calls[1]["messages"][-1]
    assert seen["role"] == "tool" and seen["is_error"] and "ids look like A-1234" in seen["content"]


def test_step_limit_stops_the_run_and_answers_every_call():
    world = HelplineWorld()
    forever = ScriptedModel(lambda messages, system, tools: [call("get_policy", topic="returns")] * 3)
    run = run_agent(forever, world.tools(), "What is the returns policy?", max_steps=4)
    assert run.stop_reason == "max_steps" and len(run.steps) == 4 and run.final == ""
    asked = [tc.id for m in run.messages for tc in m.get("tool_calls", [])]
    answered = [m["tool_call_id"] for m in run.messages if m["role"] == "tool"]
    assert asked == answered and len(asked) == 6


def test_state_check_catches_a_refund_the_reply_hides():
    """The model forgets the restocking fee and still says something reassuring."""
    world = HelplineWorld()
    careless = ScriptedModel.replay([
        call("lookup_order", order_id="A-1003"),
        call("issue_refund", order_id="A-1003", amount=68.50, reason="return"),
        "Your refund for the speaker is on its way.",
    ])
    run = run_agent(careless, world.tools(), "I'd like to return the speaker from A-1003. I've used it.", system=SYSTEM_PROMPT)
    assert run.stop_reason == "final"  # the run looks fine
    assert refund_problems(world) == ["R-0001: $68.50 is not the refundable price of any item on A-1003 [58.23]"]
