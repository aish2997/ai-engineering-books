"""A handoff in plain Python: the conversation moves to another agent, whole.

    python -m ch11.handoff

Kvartal's front desk decides who should deal with a customer message and
transfers the conversation. Unlike a sub-agent call, nothing comes back to
the first agent: the specialist takes over and answers the user.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

from agentkit import Tool, ToolError, execute, tool
from common import Message, ScriptedModel, assistant, call, get_model, tool_result, user
from common.llm import Model, Response, ToolSpec

from .kvartal import filing_tools

INVOICES = {"INV-2291": {"plan": "Kvartal Pro", "amount_sek": 4900, "charges": ["2026-11-01", "2026-11-01"], "status": "charged twice"}}


def lookup_invoice(invoice_id: str) -> dict:
    """Look up one invoice: plan, amount and the dates the card was charged."""
    if invoice_id not in INVOICES:
        raise ToolError(f"no invoice {invoice_id!r}")
    return INVOICES[invoice_id]


@dataclass
class AgentSpec:
    name: str
    system: str
    model: Model
    tools: list[Tool]
    handoffs: tuple[str, ...] = ()  # names of agents this one may transfer to

    def specs(self) -> list[ToolSpec]:
        transfers = [{"name": f"transfer_to_{n}", "description": f"Hand the conversation to the {n} agent.",
                      "input_schema": {"type": "object", "properties": {}, "required": []}} for n in self.handoffs]
        return [t.spec() for t in self.tools] + transfers


def run_with_handoffs(agents: dict[str, AgentSpec], start: str, task: str, keep: Callable[[Message], bool] = lambda m: True):
    """Returns (name of the agent that answered, its answer, input tokens per model call)."""
    current, messages, prompts = agents[start], [user(task)], []
    while True:
        reply = current.model.chat(messages, system=current.system, tools=current.specs())
        prompts.append((current.name, reply.input_tokens))
        messages.append(assistant(reply))
        if not reply.tool_calls:
            return current.name, reply.text, prompts
        for tc in reply.tool_calls:
            target = tc.name.removeprefix("transfer_to_")
            if tc.name.startswith("transfer_to_") and target in current.handoffs:
                messages.append(tool_result(tc, f"conversation transferred to {target}"))
                current = agents[target]  # new instructions and tools; the same messages
                messages = [m for m in messages if keep(m)]
            else:
                result, is_error = execute({t.name: t for t in current.tools}, tc)
                messages.append(tool_result(tc, result, is_error))


def front_desk_policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> Response:
    text = messages[0]["content"].lower()
    return call("transfer_to_billing" if "charged" in text or "invoice" in text else "transfer_to_research")


def billing_policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> Response:
    looked_up = [m for m in messages if m["role"] == "tool" and m["name"] == "lookup_invoice"]
    if not looked_up:
        return call("lookup_invoice", invoice_id="INV-2291")
    return "You're right: invoice INV-2291 shows two charges of SEK 4,900 on 1 November, and the second is a duplicate."


def build_agents() -> dict[str, AgentSpec]:
    return {
        "front_desk": AgentSpec("front_desk", "You are Kvartal's front desk. Decide who should handle the message and transfer it. Do not answer yourself.",
                                get_model(ScriptedModel(front_desk_policy)), [], handoffs=("billing", "research")),
        "billing": AgentSpec("billing", "You handle Kvartal subscription and invoice questions.",
                             get_model(ScriptedModel(billing_policy)), [tool(lookup_invoice)]),
        "research": AgentSpec("research", "You answer questions about company filings.",
                              get_model(ScriptedModel(lambda m, s, t: "...")), filing_tools()),
    }


def main() -> None:
    task = "I was charged twice for Kvartal Pro this month. The invoice is INV-2291."
    answered_by, answer, prompts = run_with_handoffs(build_agents(), "front_desk", task)
    for name, tokens in prompts:
        print(f"model call by {name:<11} input tokens {tokens}")
    print(f"answered by: {answered_by}\n{answer}")


if __name__ == "__main__":
    main()
