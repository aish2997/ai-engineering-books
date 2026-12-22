"""Exercise 3: a model that never stops, and the limit that stops it in each version.

Run from the code/ folder:  python -m ch09.solutions.ex3_runaway_loop
"""

from __future__ import annotations

import asyncio
import logging

from google.adk.agents.run_config import RunConfig
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from langchain_core.messages import HumanMessage
from pydantic_ai import UsageLimits
from pydantic_ai.models.function import FunctionModel

from agentkit import run_agent, tool
from ch09 import helpline_case as case
from ch09 import with_adk, with_agent_framework, with_langgraph, with_pydantic_ai
from common.llm import call
from worlds.helpline import HelplineWorld

TASK = "Where is order A-1002?"


def stuck(messages, system, tools):
    """A model caught in a loop: it looks the same order up for ever."""
    case.REQUESTS.append({})
    return call("lookup_order", order_id="A-1002")


def own_loop(world: HelplineWorld) -> str:
    run = run_agent(case.scripted_model(), [tool(f) for f in case.make_tools(world)], TASK, max_steps=5)
    return f"returned normally with stop_reason={run.stop_reason!r}"


def langgraph(world: HelplineWorld) -> str:
    graph = with_langgraph.build_graph(with_langgraph.ScriptedChatModel(), world)
    graph.invoke({"messages": [HumanMessage(TASK)]}, config={"recursion_limit": 10})  # 10 node visits = 5 round trips
    return "returned normally"


def pydantic_ai(world: HelplineWorld) -> str:
    model = FunctionModel(with_pydantic_ai.scripted_function())
    with_pydantic_ai.agent.run_sync(TASK, deps=world, model=model, usage_limits=UsageLimits(request_limit=5))
    return "returned normally"


def adk(world: HelplineWorld) -> str:
    async def go() -> None:
        sessions = InMemorySessionService()
        await sessions.create_session(app_name="helpline", user_id="customer", session_id="s1")
        runner = Runner(agent=with_adk.build_agent(world, with_adk.scripted_callback()), app_name="helpline", session_service=sessions)
        message = types.Content(role="user", parts=[types.Part(text=TASK)])
        events = 0
        async for _ in runner.run_async(user_id="customer", session_id="s1", new_message=message, run_config=RunConfig(max_llm_calls=5)):
            events += 1
            if events >= 40:  # our own cap: see the note printed below
                return "stopped by our own event counter after 40 events; max_llm_calls=5 never fired"
        return "returned normally"

    return asyncio.run(go())


def agent_framework(world: HelplineWorld) -> str:
    client = with_agent_framework.ScriptedChatClient()
    agent = with_agent_framework.build_agent(client, world)
    client.function_invocation_configuration["max_iterations"] = 5
    response = asyncio.run(agent.run(TASK))
    return f"returned normally with text {response.text!r}"


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    case.active_policy = stuck
    for name, attempt in [("own loop, max_steps=5", own_loop), ("LangGraph, recursion_limit=10", langgraph),
                          ("Pydantic AI, request_limit=5", pydantic_ai), ("Google ADK, max_llm_calls=5", adk),
                          ("Agent Framework, max_iterations=5", agent_framework)]:
        case.REQUESTS.clear()
        try:
            result = attempt(HelplineWorld())
        except Exception as exc:
            result = f"raised {type(exc).__name__}: {str(exc).splitlines()[0][:90]}"
        print(f"{name:<34} model calls: {len(case.REQUESTS):>2}  {result}")
    print("\nNote: ADK counts a model call after before_model_callback has had its chance to answer, so the\n"
          "callback-based fake is not counted against max_llm_calls. Test that limit with a real model.")
