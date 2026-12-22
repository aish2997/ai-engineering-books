"""Version 5: the Helpline agent with Microsoft Agent Framework.

Run from the code/ folder:  python -m ch09.with_agent_framework
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Mapping, Sequence
from typing import Any

from agent_framework import Agent, BaseChatClient, ChatResponse, Content, FunctionInvocationLayer, Message

from ch09.helpline_case import SYSTEM_PROMPT, Outcome, make_tools, run_all, scripted_model
from common.llm import ToolCall
from worlds.helpline import HelplineWorld

# --- the agent ------------------------------------------------------------------


def build_agent(client: Any, world: HelplineWorld, detailed_errors: bool = True) -> Agent:
    # By default a failed tool call reaches the model as "Error: Function failed."
    # with the reason withheld. Helpline's errors are written for the model, so pass them on.
    client.function_invocation_configuration["include_detailed_errors"] = detailed_errors
    client.function_invocation_configuration["max_iterations"] = 10
    return Agent(client=client, name="helpline", instructions=SYSTEM_PROMPT, tools=make_tools(world))


async def run_async(task: str, world: HelplineWorld, agent: Agent | None = None) -> Outcome:
    agent = agent or build_agent(ScriptedChatClient(), world)
    response = await agent.run(task)
    contents = [c for m in response.messages for c in m.contents]
    failed = {c.call_id for c in contents if c.type == "function_result" and c.exception}
    calls = [(c.name, c.parse_arguments(), c.call_id in failed) for c in contents if c.type == "function_call"]
    return Outcome(calls=calls, final=response.text)


def run(task: str, world: HelplineWorld) -> Outcome:
    return asyncio.run(run_async(task, world))


# --- offline: a chat client that asks the book's scripted model -------------------


class ScriptedChatClient(FunctionInvocationLayer, BaseChatClient):
    """A chat client with the framework's tool-calling loop on top of a scripted model."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.inner = scripted_model()

    def _inner_get_response(self, *, messages: Sequence[Message], stream: bool = False,
                            options: Mapping[str, Any], **kwargs: Any) -> Awaitable[ChatResponse]:
        specs = [{"name": t.name, "description": t.description, "input_schema": t.parameters()} for t in options.get("tools", [])]
        reply = self.inner.chat(_to_book(messages), system=options.get("instructions", ""), tools=specs)
        contents = [Content.from_function_call(tc.id, tc.name, arguments=tc.args) for tc in reply.tool_calls]
        message = Message(role="assistant", contents=contents or [reply.text])

        async def respond() -> ChatResponse:
            return ChatResponse(messages=[message], response_id=f"scripted-{len(self.inner.calls)}")

        return respond()


def _to_book(messages: Sequence[Message]) -> list[dict]:
    out: list[dict] = []
    names: dict[str, str] = {}  # a function result carries the call id, not the tool's name
    for m in messages:
        for c in m.contents:
            if c.type == "function_call":
                names[c.call_id] = c.name
                out.append({"role": "assistant", "content": "", "tool_calls": [ToolCall(c.name, c.parse_arguments(), c.call_id)]})
            elif c.type == "function_result":
                out.append({"role": "tool", "tool_call_id": c.call_id, "name": names[c.call_id], "content": str(c.result)})
            elif c.type == "text" and m.role == "user":
                out.append({"role": "user", "content": c.text})
    return out


if __name__ == "__main__":
    run_all(run)
