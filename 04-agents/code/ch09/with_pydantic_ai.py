"""Version 3: the Helpline agent with Pydantic AI.

Run from the code/ folder:  python -m ch09.with_pydantic_ai
"""

from __future__ import annotations

import os

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")  # 2.x prints a start-up banner otherwise

from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolCallPart, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import UsageLimits

from agentkit import ToolError
from ch09.helpline_case import DESCRIPTIONS, SYSTEM_PROMPT, Outcome, run_all, scripted_model
from common.llm import ToolCall
from worlds.helpline import HelplineWorld

# --- the agent ------------------------------------------------------------------

# No model here: it is supplied per run, so tests can pass a fake one.
agent = Agent(instructions=SYSTEM_PROMPT, deps_type=HelplineWorld, retries=2)


@agent.tool(description=DESCRIPTIONS["lookup_order"])
def lookup_order(ctx: RunContext[HelplineWorld], order_id: str) -> dict:
    return _recoverable(ctx.deps.lookup_order, order_id)


@agent.tool(description=DESCRIPTIONS["get_policy"])
def get_policy(ctx: RunContext[HelplineWorld], topic: str) -> str:
    return _recoverable(ctx.deps.get_policy, topic)


@agent.tool(description=DESCRIPTIONS["issue_refund"])
def issue_refund(ctx: RunContext[HelplineWorld], order_id: str, amount: float, reason: str) -> dict:
    return _recoverable(ctx.deps.issue_refund, order_id, amount, reason)


@agent.tool(description=DESCRIPTIONS["escalate_to_human"])
def escalate_to_human(ctx: RunContext[HelplineWorld], order_id: str, reason: str) -> dict:
    return _recoverable(ctx.deps.escalate_to_human, order_id, reason)


def _recoverable(operation, *args):
    """Turn the shop's ToolError into the exception Pydantic AI sends back to the model."""
    try:
        return operation(*args)
    except ToolError as exc:
        raise ModelRetry(f"error: {exc}") from exc


def run(task: str, world: HelplineWorld) -> Outcome:
    result = agent.run_sync(task, deps=world, model=FunctionModel(scripted_function()), usage_limits=UsageLimits(request_limit=10))
    parts = [p for m in result.all_messages() for p in m.parts]
    failed = {p.tool_call_id for p in parts if isinstance(p, ToolReturnPart) and p.outcome != "success"}
    calls = [(p.tool_name, p.args_as_dict(), p.tool_call_id in failed) for p in parts if isinstance(p, ToolCallPart)]
    return Outcome(calls=calls, final=result.output)


# --- offline: a FunctionModel that asks the book's scripted model ----------------


def scripted_function():
    inner = scripted_model()

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        specs = [{"name": t.name, "description": t.description, "input_schema": t.parameters_json_schema} for t in info.function_tools]
        reply = inner.chat(_to_book(messages), system=info.instructions or "", tools=specs)
        parts = [ToolCallPart(tc.name, tc.args, tc.id) for tc in reply.tool_calls]
        return ModelResponse(parts=[TextPart(reply.text)] if reply.text else parts)

    return respond


def _to_book(messages: list[ModelMessage]) -> list[dict]:
    out: list[dict] = []
    for m in messages:
        if isinstance(m, ModelResponse):
            calls = [ToolCall(p.tool_name, p.args_as_dict(), p.tool_call_id) for p in m.parts if isinstance(p, ToolCallPart)]
            out.append({"role": "assistant", "content": "", "tool_calls": calls})
        elif isinstance(m, ModelRequest):
            for p in m.parts:
                if isinstance(p, UserPromptPart):
                    out.append({"role": "user", "content": p.content})
                elif isinstance(p, ToolReturnPart):
                    out.append({"role": "tool", "tool_call_id": p.tool_call_id, "name": p.tool_name, "content": p.model_response_str()})
    return out


if __name__ == "__main__":
    run_all(run)
