"""The same assertions against all five versions.

Run from the code/ folder:  python -m pytest ch09 -q
"""

from __future__ import annotations

import pytest

from ch09 import own_loop, with_adk, with_agent_framework, with_langgraph, with_pydantic_ai
from ch09.helpline_case import SCENARIOS
from worlds.helpline import HelplineWorld

VERSIONS = [own_loop, with_langgraph, with_pydantic_ai, with_adk, with_agent_framework]
TASKS = dict(SCENARIOS)


@pytest.fixture(params=VERSIONS, ids=lambda m: m.__name__.split(".")[-1])
def version(request):
    return request.param


def test_unopened_item_is_refunded_in_full(version):
    world = HelplineWorld()
    version.run(TASKS["unopened return"], world)
    assert world.snapshot()["refunds"] == [["A-1001", 29.99]]


def test_opened_item_loses_the_restocking_fee(version):
    world = HelplineWorld()
    outcome = version.run(TASKS["opened return"], world)
    assert world.snapshot()["refunds"] == [["A-1008", 50.15]]  # $59.00 less 15%
    assert "get_policy" in [name for name, _, _ in outcome.calls]


def test_refund_over_the_limit_is_escalated_not_paid(version):
    world = HelplineWorld()
    outcome = version.run(TASKS["large refund"], world)
    assert world.refunds == []
    assert world.snapshot()["escalations"] == ["A-1007"]
    assert outcome.calls[0] == ("lookup_order", {"order_id": "1007"}, True)  # the bad id came back as an error
