"""Version 4: the Helpline agent with Google's Agent Development Kit (ADK).

Run from the code/ folder:  python -m ch09.with_adk
"""

from __future__ import annotations

import asyncio
import functools
import json
from typing import Any, Callable

from google.adk.agents import Agent
from google.adk.agents.callback_context import CallbackContext
from google.adk.models import LlmRequest, LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from agentkit import ToolError
from ch09.helpline_case import SYSTEM_PROMPT, Outcome, make_tools, run_all, scripted_model
from common.llm import ToolCall
from worlds.helpline import HelplineWorld

# --- the agent ------------------------------------------------------------------


def errors_as_results(fn: Callable[..., Any]) -> Callable[..., Any]:
    """ADK tools report failure in the returned dict; an exception would end the run."""

    @functools.wraps(fn)  # keeps the name, docstring and signature ADK builds the schema from
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except ToolError as exc:
            return {"status": "error", "error": str(exc)}

    return wrapper


def build_agent(world: HelplineWorld, before_model_callback: Callable[..., Any] | None = None,
                wrap: Callable[..., Any] = errors_as_results) -> Agent:
    return Agent(
        name="helpline",
        model="gemini-flash-latest",  # never called offline: the callback below answers first
        instruction=SYSTEM_PROMPT,
        tools=[wrap(fn) for fn in make_tools(world)],
        before_model_callback=before_model_callback,
    )


async def run_async(task: str, world: HelplineWorld, agent: Agent | None = None) -> Outcome:
    sessions = InMemorySessionService()
    await sessions.create_session(app_name="helpline", user_id="customer", session_id="s1")
    runner = Runner(agent=agent or build_agent(world, scripted_callback()), app_name="helpline", session_service=sessions)
    message = types.Content(role="user", parts=[types.Part(text=task)])
    outcome, failed = Outcome(), set()
    async for event in runner.run_async(user_id="customer", session_id="s1", new_message=message):
        for part in event.content.parts if event.content else []:
            if part.function_call:
                outcome.calls.append((part.function_call.name, dict(part.function_call.args), part.function_call.id))
            elif part.function_response and part.function_response.response.get("status") == "error":
                failed.add(part.function_response.id)
            elif part.text and event.is_final_response():
                outcome.final = part.text
    outcome.calls = [(name, args, call_id in failed) for name, args, call_id in outcome.calls]
    return outcome


def run(task: str, world: HelplineWorld) -> Outcome:
    return asyncio.run(run_async(task, world))


# --- offline: a callback that answers instead of the model -----------------------


def scripted_callback() -> Callable[..., LlmResponse]:
    inner = scripted_model()

    def before_model(callback_context: CallbackContext, llm_request: LlmRequest) -> LlmResponse:
        specs = [{"name": d.name, "description": d.description, "input_schema": d.parameters_json_schema}
                 for t in llm_request.config.tools for d in t.function_declarations]
        reply = inner.chat(_to_book(llm_request.contents), system=str(llm_request.config.system_instruction), tools=specs)
        parts = [types.Part(function_call=types.FunctionCall(name=tc.name, args=tc.args, id=tc.id)) for tc in reply.tool_calls]
        return LlmResponse(content=types.Content(role="model", parts=parts or [types.Part(text=reply.text)]))

    return before_model


def _to_book(contents: list[types.Content]) -> list[dict]:
    out: list[dict] = []
    for content in contents:
        for part in content.parts:
            if part.function_call:
                fc = part.function_call
                out.append({"role": "assistant", "content": "", "tool_calls": [ToolCall(fc.name, dict(fc.args), fc.id)]})
            elif part.function_response:
                fr = part.function_response
                result = fr.response.get("result", fr.response)  # ADK wraps non-dict results as {"result": ...}
                text = f"error: {result['error']}" if fr.response.get("status") == "error" else result
                out.append({"role": "tool", "tool_call_id": fr.id, "name": fr.name, "content": text if isinstance(text, str) else json.dumps(text)})
            elif part.text:
                out.append({"role": "user", "content": part.text})
    return out


if __name__ == "__main__":
    run_all(run)
