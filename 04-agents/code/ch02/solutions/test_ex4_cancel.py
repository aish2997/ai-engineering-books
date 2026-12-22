"""Exercise 4: test that a refused cancellation changes nothing and is reported.

Run from the code/ folder:  python -m pytest ch02/solutions -q
"""

from agentkit import run_agent
from common import ScriptedModel, call
from worlds.helpline import SYSTEM_PROMPT, HelplineWorld


def test_shipped_order_is_not_cancelled():
    world = HelplineWorld()
    before = world.snapshot()
    model = ScriptedModel.replay([
        call("lookup_order", order_id="A-1002"),
        call("cancel_order", order_id="A-1002"),
        "I'm sorry, order A-1002 has already shipped, so it can no longer be cancelled. You can return it once it arrives.",
    ])
    run = run_agent(model, world.tools(), "Please cancel order A-1002.", system=SYSTEM_PROMPT)
    assert run.tool_names() == ["lookup_order", "cancel_order"]
    assert run.steps[1].is_error and "can no longer be cancelled" in run.steps[1].result
    assert world.snapshot() == before  # the refused call changed nothing
    assert "can no longer be cancelled" in run.final  # and the customer was told
    assert run.stop_reason == "final"
