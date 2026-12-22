"""Tests for the redesigned tools. Run from code/: python -m pytest ch03 -q"""

import json

import pytest

from agentkit import execute
from common import call
from worlds.helpline import HelplineWorld

from ch03.compare import TASKS, outcome_ok, run_task
from ch03.tools import HelplineTools


@pytest.fixture
def env():
    world = HelplineWorld()
    return world, {t.name: t for t in HelplineTools(world).tools()}


def test_every_tool_says_whether_it_writes(env):
    _, tools = env
    for t in tools.values():
        assert t.description.startswith(("Read-only.", "WRITES:")), t.name


def test_schemas_reject_unknown_arguments(env):
    _, tools = env
    assert all(t.input_schema["additionalProperties"] is False for t in tools.values())


def test_bad_order_id_error_shows_the_format(env):
    _, tools = env
    result, is_error = execute(tools, call("get_order", order_id="1007"))
    assert is_error and "A-1003" in result and "nothing was done" in result


def test_refund_amount_is_computed_by_the_tool(env):
    world, tools = env
    result, is_error = execute(tools, call("refund_item", order_id="A-1003", sku="SPK-12", reason="changed_mind"))
    assert not is_error and json.loads(result)["amount"] == 58.23
    assert world.refunds[0]["amount"] == 58.23


def test_refund_is_idempotent(env):
    world, tools = env
    refund = call("refund_item", order_id="A-1005", sku="PAD-02", reason="changed_mind")
    execute(tools, refund)
    result, is_error = execute(tools, refund)
    assert not is_error and json.loads(result)["already_refunded"] is True
    assert len(world.refunds) == 1


def test_refund_over_limit_is_refused_with_a_next_step(env):
    world, tools = env
    result, is_error = execute(tools, call("refund_item", order_id="A-1007", sku="MON-27", reason="changed_mind"))
    assert is_error and "escalate_to_human" in result and "Nothing was refunded" in result
    assert world.refunds == []


def test_refund_outside_window_is_refused(env):
    world, tools = env
    result, is_error = execute(tools, call("refund_item", order_id="A-1006", sku="HDP-21", reason="defective"))
    assert is_error and "43 days" in result and world.refunds == []


@pytest.mark.parametrize("task", list(TASKS))
def test_redesigned_tools_reach_the_right_outcome(task):
    run, world, _ = run_task(task, "new")
    assert run.stop_reason == "final" and outcome_ok(task, world)


def test_rest_tools_fail_the_return_task_silently():
    run, world, _ = run_task("return", "rest")
    assert "58.23" in run.final  # the agent says one thing
    assert world.refunds[0]["amount"] == 0.58  # and the shop did another
