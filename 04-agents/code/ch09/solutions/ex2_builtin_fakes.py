"""Exercise 2: test with each framework's own fake model instead of the book's adapter.

LangGraph: `GenericFakeChatModel` replays a fixed list of messages.
Pydantic AI: `TestModel` invents arguments from the tool schemas and calls every tool.

Run from the code/ folder:  python -m pytest ch09/solutions/ex2_builtin_fakes.py -q
"""

from __future__ import annotations

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from pydantic_ai import UnexpectedModelBehavior
from pydantic_ai.models.test import TestModel

from ch09 import with_langgraph, with_pydantic_ai
from worlds.helpline import HelplineWorld


class FakeToolCallingModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):  # the fake has no bind_tools of its own
        return self


def tool_call(name: str, call_id: str, **args) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}])


def test_langgraph_with_a_replayed_script():
    script = iter([
        tool_call("lookup_order", "c1", order_id="A-1001"),
        tool_call("issue_refund", "c2", order_id="A-1001", amount=29.99, reason="unopened return"),
        "Refunded $29.99.",
    ])
    world = HelplineWorld()
    graph = with_langgraph.build_graph(FakeToolCallingModel(messages=script), world)
    state = graph.invoke({"messages": [HumanMessage("Please refund the mouse from A-1001.")]})
    assert state["messages"][-1].content == "Refunded $29.99."
    assert world.snapshot()["refunds"] == [["A-1001", 29.99]]


def test_pydantic_ai_test_model_is_only_a_smoke_test():
    # TestModel builds arguments from the tool schema ("a" for a string), so lookup_order("a")
    # fails the shop's validation every time. After the agent's two allowed retries the run
    # stops with UnexpectedModelBehavior. That proves the tool is registered and its errors
    # travel back as retries; it says nothing about whether the agent behaves well.
    world = HelplineWorld()
    with with_pydantic_ai.agent.override(model=TestModel(call_tools=["lookup_order"])):
        with pytest.raises(UnexpectedModelBehavior, match="lookup_order"):
            with_pydantic_ai.agent.run_sync("Refund order A-1001.", deps=world)
    assert world.refunds == []
