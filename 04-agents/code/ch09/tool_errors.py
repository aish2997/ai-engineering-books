"""What each framework does, with its default settings, when a tool raises.

The "large refund" scenario makes the model pass a bad order id, so the
first tool call raises `ToolError`. The five agent files each add a few
lines to turn that into text the model can read. This script removes those
lines and reports what happens instead.

Run from the code/ folder:  python -m ch09.tool_errors
"""

from __future__ import annotations

import asyncio
import logging
from typing import Callable

from langchain_core.messages import HumanMessage
from langgraph.prebuilt import ToolNode
from pydantic_ai import Agent as PydanticAgent
from pydantic_ai.models.function import FunctionModel

from ch09 import helpline_case as case
from ch09 import with_adk, with_agent_framework, with_langgraph, with_pydantic_ai
from worlds.helpline import HelplineWorld

TASK = case.SCENARIOS[2][1]


def langgraph_default(world: HelplineWorld) -> None:
    default_node = ToolNode(case.make_tools(world))  # no handle_tool_errors argument
    graph = with_langgraph.build_graph(with_langgraph.ScriptedChatModel(), world, tool_node=default_node)
    graph.invoke({"messages": [HumanMessage(TASK)]})


def pydantic_ai_default(world: HelplineWorld) -> None:
    plain = PydanticAgent(instructions=case.SYSTEM_PROMPT, tools=case.make_tools(world))  # tools raise ToolError, not ModelRetry
    plain.run_sync(TASK, model=FunctionModel(with_pydantic_ai.scripted_function()))


def adk_default(world: HelplineWorld) -> None:
    agent = with_adk.build_agent(world, with_adk.scripted_callback(), wrap=lambda fn: fn)
    asyncio.run(with_adk.run_async(TASK, world, agent))


def agent_framework_default(world: HelplineWorld) -> None:
    agent = with_agent_framework.build_agent(with_agent_framework.ScriptedChatClient(), world, detailed_errors=False)
    asyncio.run(with_agent_framework.run_async(TASK, world, agent))


def report(name: str, attempt: Callable[[HelplineWorld], None]) -> None:
    case.REQUESTS.clear()
    world = HelplineWorld()
    try:
        attempt(world)
    except Exception as exc:  # the run itself failed
        print(f"{name:<26} run raised {type(exc).__name__}: {exc}")
        return
    seen = case.REQUESTS[1]["messages"][-1]["content"]
    print(f"{name:<26} run finished; the model was told: {seen!r}; escalations: {world.snapshot()['escalations']}")


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)  # the frameworks log the failure too; keep the output to one line each
    report("LangGraph ToolNode", langgraph_default)
    report("Pydantic AI", pydantic_ai_default)
    report("Google ADK", adk_default)
    report("Microsoft Agent Framework", agent_framework_default)
