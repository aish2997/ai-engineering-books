"""Kvartal's research task, as one agent and as an orchestrator with sub-agents."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

from agentkit import Run, Tool, run_agent, tool

from .fanout import run_agent_parallel
from .kvartal import filing_tools
from .meter import Metered, Usage
from .scripted import model_for, orchestrator_policy, reader_policy, single_policy

ANALYST_SYSTEM = (
    "You are Kvartal's research analyst. Answer questions about listed companies using only their filings. "
    "Quote figures exactly as reported and name the filing each one comes from."
)

READER_SYSTEM = (
    "You read one company's filings for a lead analyst. You receive a brief; the brief is everything you know about "
    "the task. Use list_filings and read_filing, then reply with exactly what the brief asks for. Your reply is the "
    "only thing the lead analyst will see: they do not see the filings or your tool calls."
)

ORCHESTRATOR_SYSTEM = (
    "You are Kvartal's lead research analyst. You do not read filings yourself. For each company, call "
    "research_company; a separate analyst with no knowledge of this conversation does the reading. "
    "Then write the answer from what they send back."
)

BRIEFING_RULES = (
    "\n\nEvery brief must state: the goal and what it is for; the exact metric and periods; "
    "what to return and in what form, with a length limit; and what to do when something is missing."
)


@dataclass
class Result:
    final: str
    usages: list[Usage]
    run: Run
    sub_runs: list[Run] = field(default_factory=list)


def run_single(question: str) -> Result:
    model = Metered(model_for(single_policy), "single analyst")
    run = run_agent(model, filing_tools(), question, system=ANALYST_SYSTEM, max_steps=30)
    return Result(run.final, [model.usage], run)


def research_tool(usages: list[Usage], sub_runs: list[Run], max_sub_agents: int = 8) -> Tool:
    """The sub-agent, wrapped as a tool: each call is a fresh agent run with its own context."""
    lock = threading.Lock()

    def research_company(company: str, brief: str) -> str:
        """Send one analyst to read one company's filings. They know nothing except the brief you write."""
        with lock:
            if len(usages) > max_sub_agents:  # usages[0] is the orchestrator's own
                return "error: sub-agent budget for this task is used up; answer from what you have"
            model = Metered(model_for(reader_policy), f"reader: {company}")
            usages.append(model.usage)
        # A new message list, a new system prompt, a smaller tool set. Nothing is shared with the caller.
        run = run_agent(model, filing_tools(), brief, system=READER_SYSTEM, max_steps=8)
        with lock:
            sub_runs.append(run)
        return run.final  # only this crosses back

    return tool(research_company)


def run_multi(question: str, briefing_rules: bool = True, parallel: bool = True) -> Result:
    model = Metered(model_for(orchestrator_policy), "orchestrator")
    usages, sub_runs = [model.usage], []
    system = ORCHESTRATOR_SYSTEM + (BRIEFING_RULES if briefing_rules else "")
    loop = run_agent_parallel if parallel else run_agent
    run = loop(model, [research_tool(usages, sub_runs)], question, system=system)
    # Threads finish in any order; list the sub-agents in the order they were asked for.
    order = [step.call.args["company"] for step in run.steps]
    usages[1:] = sorted(usages[1:], key=lambda u: order.index(u.name.removeprefix("reader: ")))
    sub_runs.sort(key=lambda r: next(i for i, name in enumerate(order) if name in r.task))
    return Result(run.final, usages, run, sub_runs)
