"""Exercise 4: hand off without the first agent's tool traffic.

    python -m ch11.solutions.ex4_handoff_filter

The front desk first reads a long account record. The billing agent does not
need it. A filter on the handoff drops tool results (and the assistant turns
that asked for them) before the specialist sees the conversation.
"""

from __future__ import annotations

from typing import Sequence

from agentkit import tool
from common import Message, ScriptedModel, call, get_model
from common.llm import Response, ToolSpec

from ..handoff import build_agents, run_with_handoffs

ACCOUNT_RECORD = "Account 88213, Kvartal Pro, 14 seats. " + "Login history: " + "2026-11-03 08:13 Stockholm; " * 60


def get_account(email: str) -> str:
    """Fetch the customer's account record."""
    return ACCOUNT_RECORD


def front_desk_policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> Response:
    if not any(m["role"] == "tool" for m in messages):
        return call("get_account", email="ines@example.com")
    return call("transfer_to_billing")


def only_conversation(message: Message) -> bool:
    return message["role"] == "user" or (message["role"] == "assistant" and not message.get("tool_calls"))


def main() -> None:
    task = "I was charged twice for Kvartal Pro this month. The invoice is INV-2291."
    for label, keep in (("whole history", lambda m: True), ("filtered", only_conversation)):
        agents = build_agents()
        agents["front_desk"].model = get_model(ScriptedModel(front_desk_policy))
        agents["front_desk"].tools = [tool(get_account)]
        answered_by, answer, prompts = run_with_handoffs(agents, "front_desk", task, keep=keep)
        billing = [tokens for name, tokens in prompts if name == "billing"]
        print(f"{label:<14} answered by {answered_by}; billing agent's prompts: {billing} tokens")
    print("The filter saves tokens and loses whatever the first agent learned. Pass a short note in the handoff if the specialist needs any of it.")


if __name__ == "__main__":
    main()
