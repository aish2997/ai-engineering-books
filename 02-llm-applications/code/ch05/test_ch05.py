"""Run from the code/ folder:  python -m pytest ch05 -q"""

import json

import pytest

from common import ScriptedModel, call, user

from .helpline import helpline_model
from .loop import StepLimitReached, run_turn
from .orders import ORDERS, reset_orders
from .tool_choice import TOOLS, NoToolCall, chat_with_choice
from .tools import execute


@pytest.fixture(autouse=True)
def fresh_orders():
    reset_orders()
    yield
    reset_orders()


def run(name: str, **args):
    tc = call(name, **args)
    tc.id = "call_test"
    return execute(tc)


def test_valid_call_returns_json():
    result = run("lookup_order", order_id="A-1002")
    assert "is_error" not in result
    assert json.loads(result["content"])["status"] == "shipped"


@pytest.mark.parametrize(
    "name, args, expected",
    [
        ("lookup_order", {"order_id": "1001"}, "should match pattern"),
        ("lookup_order", {}, "Field required"),
        ("lookup_order", {"order_id": "A-1001", "admin": True}, "Extra inputs"),
        ("lookup_order", {"order_id": "A-1009"}, "No order A-1009"),
        ("delete_everything", {}, "Unknown tool"),
        ("cancel_order", {"order_id": "A-1001"}, "can no longer be cancelled"),
    ],
)
def test_failures_become_error_results(name, args, expected):
    result = run(name, **args)
    assert result["is_error"] is True
    assert expected in result["content"]


def test_other_customers_order_looks_missing():
    tc = call("lookup_order", order_id="A-2001")
    assert execute(tc, customer_id="C-501")["is_error"] is True
    assert "is_error" not in execute(tc, customer_id="C-733")


def test_loop_cancels_processing_order():
    messages = [user("Please cancel my order A-1004.")]
    reply = run_turn(helpline_model(), messages)
    assert ORDERS["A-1004"]["status"] == "cancelled"
    assert "$89.00" in reply.text


def test_every_tool_call_has_a_result():
    messages = [user("Where are my orders A-1001 and A-1002?")]
    run_turn(helpline_model(), messages)
    asked = [tc.id for m in messages for tc in m.get("tool_calls", [])]
    answered = [m["tool_call_id"] for m in messages if m["role"] == "tool"]
    assert asked == answered and len(asked) == 2


def test_step_limit():
    stuck = ScriptedModel(lambda m, s, t: call("lookup_order", order_id="A-1009"))
    with pytest.raises(StepLimitReached):
        run_turn(stuck, [user("Where is A-1009?")], max_steps=3)
    assert len(stuck.calls) == 3


def test_tool_choice_none_sends_no_tools():
    model = helpline_model()
    chat_with_choice(model, [user("Where is my order A-1002?")], TOOLS, "none")
    assert model.calls[-1]["tools"] == []


def test_required_raises_when_model_answers_in_text():
    chatty = ScriptedModel([], default="Happy to help!")
    with pytest.raises(NoToolCall):
        chat_with_choice(chatty, [user("hi")], TOOLS, "required")
