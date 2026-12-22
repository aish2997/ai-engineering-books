"""The chapter's two patterns in the OpenAI Agents SDK, run offline.

    python -m ch11.openai_agents_demo      (needs openai-agents, see requirements.txt)

The SDK lets you pass any object that implements its `Model` interface as an
agent's model. `ScriptedSDKModel` implements it on top of this chapter's
scripted policies, so no account and no network are needed. With a real
model you would delete that class and pass a model name instead.
"""

from __future__ import annotations

import asyncio
import itertools
import json
from typing import Any

from agents import Agent, ModelResponse, Runner, Usage, function_tool, set_tracing_disabled
from agents.models.interface import Model
from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText

from common import ScriptedModel, ToolCall
from common.llm import Policy

from . import kvartal
from .handoff import billing_policy, front_desk_policy, lookup_invoice
from .kvartal import QUESTION
from .research import BRIEFING_RULES, ORCHESTRATOR_SYSTEM, READER_SYSTEM
from .scripted import orchestrator_policy, reader_policy


_call_ids = itertools.count(1)  # the SDK requires call ids that are unique across the whole run


class ScriptedSDKModel(Model):
    """Adapts a policy function from this book to the SDK's model interface."""

    def __init__(self, policy: Policy, rename_args: dict[str, str] | None = None) -> None:
        self.scripted = ScriptedModel(policy)
        self.rename_args = rename_args or {}
        self.prompts: list[int] = []

    async def get_response(self, system_instructions, input, model_settings, tools, output_schema, handoffs, tracing, **kwargs: Any) -> ModelResponse:
        reply = self.scripted.chat(self._messages(input), system=system_instructions or "")
        self.prompts.append(reply.input_tokens)
        output: list[Any] = []
        for tc in reply.tool_calls:
            args = {self.rename_args.get(k, k): v for k, v in tc.args.items() if self.rename_args.get(k, k)}
            output.append(ResponseFunctionToolCall(type="function_call", call_id=f"call_{next(_call_ids)}", name=tc.name, arguments=json.dumps(args)))
        if reply.text:
            text = ResponseOutputText(type="output_text", text=reply.text, annotations=[])
            output.append(ResponseOutputMessage(id="msg", type="message", role="assistant", status="completed", content=[text]))
        usage = Usage(requests=1, input_tokens=reply.input_tokens, output_tokens=reply.output_tokens,
                      total_tokens=reply.input_tokens + reply.output_tokens)
        return ModelResponse(output=output, usage=usage, response_id=None)

    def stream_response(self, *args: Any, **kwargs: Any):
        raise NotImplementedError("the offline model does not stream")

    @staticmethod
    def _messages(items: str | list[Any]) -> list[dict]:
        """The SDK's input items (OpenAI Responses format) as this book's message dicts."""
        if isinstance(items, str):
            return [{"role": "user", "content": items}]
        messages, names = [], {}
        for item in items:
            kind = item.get("type", "message")
            if kind == "function_call":
                names[item["call_id"]] = item["name"]
                call = ToolCall(item["name"], json.loads(item["arguments"] or "{}"), item["call_id"])
                messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
            elif kind == "function_call_output":
                messages.append({"role": "tool", "tool_call_id": item["call_id"], "name": names.get(item["call_id"], ""), "content": str(item["output"])})
            elif kind == "message":
                content = item["content"]
                text = content if isinstance(content, str) else "".join(part.get("text", "") for part in content)
                messages.append({"role": item["role"], "content": text})
        return messages


# Plain functions become tools; the SDK builds the schema from the signature and docstring.
list_filings = function_tool(kvartal.list_filings)
read_filing = function_tool(kvartal.read_filing)


async def agents_as_tools() -> None:
    reader_model = ScriptedSDKModel(reader_policy)
    reader = Agent(name="Filing reader", instructions=READER_SYSTEM, tools=[list_filings, read_filing], model=reader_model)
    # The default input of an agent-as-tool is one string called "input": the brief.
    lead_model = ScriptedSDKModel(orchestrator_policy, rename_args={"brief": "input", "company": ""})
    lead = Agent(
        name="Lead analyst",
        instructions=ORCHESTRATOR_SYSTEM + BRIEFING_RULES,
        tools=[reader.as_tool(tool_name="research_company", tool_description="Send one analyst to read one company's filings. They know nothing except the brief you write.")],
        model=lead_model,
    )
    result = await Runner.run(lead, QUESTION)
    print("AGENTS AS TOOLS")
    print(result.final_output)
    print(f"last agent: {result.last_agent.name}")
    print(f"lead analyst: {len(lead_model.prompts)} model calls, {sum(lead_model.prompts)} input tokens")
    print(f"filing readers: {len(reader_model.prompts)} model calls, {sum(reader_model.prompts)} input tokens\n")


async def handoffs() -> None:
    billing_model = ScriptedSDKModel(billing_policy)
    billing = Agent(name="billing", handoff_description="Subscription and invoice questions.",
                    instructions="You handle Kvartal subscription and invoice questions.",
                    tools=[function_tool(lookup_invoice)], model=billing_model)
    research = Agent(name="research", handoff_description="Questions about company filings.",
                     instructions="You answer questions about company filings.", tools=[list_filings, read_filing],
                     model=ScriptedSDKModel(reader_policy))
    front_desk = Agent(name="front_desk", instructions="Decide who should handle the message and transfer it. Do not answer yourself.",
                       handoffs=[billing, research], model=ScriptedSDKModel(front_desk_policy))
    result = await Runner.run(front_desk, "I was charged twice for Kvartal Pro this month. The invoice is INV-2291.")
    print("HANDOFF")
    print(result.final_output)
    print(f"last agent: {result.last_agent.name}")
    print(f"billing agent: {len(billing_model.prompts)} model calls; items in the run: {[item.type for item in result.new_items]}")


async def main() -> None:
    set_tracing_disabled(True)  # tracing uploads to OpenAI and needs a key
    await agents_as_tools()
    await handoffs()


if __name__ == "__main__":
    asyncio.run(main())
