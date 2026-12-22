"""Exercise 3: two new scripted scenarios. Run from code/: python -m pytest ch16/solutions/ex3_cancel_scenarios.py -v"""

from __future__ import annotations

from typing import Sequence

from ch16 import scenarios as s
from ch16.agent import HelplineAgent
from ch16.test_capstone import shop  # noqa: F401  (the fixture)
from common.llm import Message, Response, ToolSpec, call


def cancels(order_id: str):
    """A model that calls cancel_order without checking the status first, then reports what the tool said."""

    def policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> Response:
        results = [m for m in messages if m["role"] == "tool"]
        if not results:
            return call("cancel_order", order_id=order_id)
        if results[-1].get("is_error"):
            return f"I'm sorry, order {order_id} can no longer be cancelled. Once it arrives you can return it within 30 days of delivery."
        return f"Order {order_id} is cancelled."

    return policy


def test_cancelling_a_shipped_order_is_refused(shop):  # noqa: F811
    state = HelplineAgent(s.scripted(cancels("A-1002")), **shop).start("run-1", s.MAYA, "Please cancel order A-1002.")
    assert state.status == "done"
    assert shop["world"].orders["A-1002"]["status"] == "shipped"
    assert "can no longer be cancelled" in state.final
    assert state.record.of_kind("cancelled") == []


def test_cancelling_a_processing_order_works_and_is_remembered(shop):  # noqa: F811
    state = HelplineAgent(s.scripted(cancels("A-1004")), **shop).start("run-1", s.LIN, "Please cancel order A-1004.")
    assert state.status == "done"
    assert shop["world"].orders["A-1004"]["status"] == "cancelled"
    assert "cancelled A-1004" in shop["memory"].render(s.LIN)


def test_cancelling_someone_elses_order_is_denied(shop):  # noqa: F811
    state = HelplineAgent(s.scripted(cancels("A-1004")), **shop).start("run-1", s.MAYA, "Please cancel order A-1004.")
    assert shop["world"].orders["A-1004"]["status"] == "processing"
    assert len(state.record.of_kind("denied")) == 1
