"""Tool walkthrough: send one Helpline run to Langfuse as a trace.

Needs `pip install langfuse` and three environment variables:
LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_BASE_URL.
Run from the code/ folder:  python -m ch14.langfuse_trace

Written from the Langfuse documentation (checked 1 December 2026). Without
credentials the SDK switches itself off and the script still runs, which is
how it was checked for this book; nothing was sent to a Langfuse server.
"""

from typing import Any, Sequence

from langfuse import get_client, propagate_attributes

from agentkit import Tool, run_agent
from common import Message, Reply, ScriptedModel, ToolSpec, get_model
from worlds.helpline import HelplineWorld

from .harness import FINAL, agent_policy, system_prompt
from .meter import LARGE, PRICES
from .tickets import TICKETS

langfuse = get_client()


class TracedModel:
    """Every model call becomes a 'generation' observation with tokens and cost."""

    def __init__(self, inner: Any, model: str) -> None:
        self.inner, self.model = inner, model

    def chat(self, messages: Sequence[Message], system: str = "", tools: Sequence[ToolSpec] | None = None,
             max_tokens: int = 16000) -> Reply:
        with langfuse.start_as_current_observation(
            as_type="generation", name="helpline-turn", model=self.model, input={"messages": len(messages)},
        ) as generation:
            reply = self.inner.chat(messages, system=system, tools=tools, max_tokens=max_tokens)
            price = PRICES[self.model]
            generation.update(
                output=reply.text or [tc.name for tc in reply.tool_calls],
                usage_details={"input": reply.input_tokens, "output": reply.output_tokens},
                cost_details={"input": reply.input_tokens * price.input / 1e6, "output": reply.output_tokens * price.output / 1e6},
            )
            return reply


def traced_tools(tools: Sequence[Tool]) -> list[Tool]:
    """Every tool call becomes a 'tool' observation with its arguments and result."""

    def wrap(t: Tool) -> Tool:
        def run(**args: Any) -> Any:
            with langfuse.start_as_current_observation(as_type="tool", name=t.name, input=args) as span:
                result = t.fn(**args)
                span.update(output=result)
                return result

        return Tool(t.name, t.description, t.input_schema, run)

    return [wrap(t) for t in tools]


def main() -> None:
    ticket = next(t for t in TICKETS if t.id == "two-items")
    world = HelplineWorld()
    model = TracedModel(get_model(ScriptedModel(agent_policy(ticket, FINAL, weak=False), name=LARGE)), LARGE)
    with langfuse.start_as_current_observation(as_type="agent", name="helpline-ticket", input=ticket.text) as root:
        with propagate_attributes(user_id="omar@example.com", session_id="ticket-48213"):
            run = run_agent(model, traced_tools(world.tools()), ticket.text, system=system_prompt(FINAL))
        root.update(output=run.final, metadata={"config": FINAL.name, "stop_reason": run.stop_reason})
    langfuse.flush()  # a short script must flush before it exits, or the trace may never be sent
    print(run.final)


if __name__ == "__main__":
    main()
