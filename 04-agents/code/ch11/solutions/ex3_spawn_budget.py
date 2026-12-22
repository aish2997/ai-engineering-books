"""Exercise 3: an orchestrator that keeps re-delegating, with and without a cap on sub-agents.

    python -m ch11.solutions.ex3_spawn_budget

This orchestrator writes vague briefs, notices that the summaries lack the
figures it needs, and asks again with the same brief. Nothing in the loop
tells it that the brief is the problem.
"""

from __future__ import annotations

from typing import Sequence

from agentkit import run_agent
from common import Message, call
from common.llm import Response, ToolSpec

from ..kvartal import COMPANIES, QUESTION
from ..meter import Metered, Usage
from ..research import ORCHESTRATOR_SYSTEM, research_tool
from ..scripted import VAGUE_BRIEF, model_for


def stubborn_policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> Response:
    last = messages[-1]
    if last["role"] == "tool" and "budget" in last["content"]:
        return "I could not get gross margin figures for the four companies, so I cannot rank them. The research briefs need to ask for gross margin by quarter."
    return [call("research_company", company=name, brief=VAGUE_BRIEF.format(company=name)) for name in COMPANIES]


def run(max_sub_agents: int, max_steps: int) -> tuple[str, list[Usage], str]:
    model = Metered(model_for(stubborn_policy), "orchestrator")
    usages: list[Usage] = [model.usage]
    result = run_agent(model, [research_tool(usages, [], max_sub_agents)], QUESTION, system=ORCHESTRATOR_SYSTEM, max_steps=max_steps)
    return result.stop_reason, usages, result.final


def main() -> None:
    for label, cap in (("no cap (step limit 40 only)", 1000), ("cap of 8 sub-agents", 8)):
        stop, usages, final = run(cap, max_steps=40)
        print(f"{label:<28} sub-agents run: {len(usages) - 1:>2}  input tokens: {sum(u.input_tokens for u in usages):>6}  stop: {stop}")
        print(f"   final: {final or '(none: the run was cut off)'}")


if __name__ == "__main__":
    main()
