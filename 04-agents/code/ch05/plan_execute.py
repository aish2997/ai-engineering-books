"""Plan-and-execute: one call writes the plan, a small loop runs each step,
a failed step sends the work back to the planner, one call writes the report.

Run from the code/ folder:  python -m ch05.plan_execute
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from agentkit import run_agent
from common import Message, Model, ScriptedModel, get_model

from .analyst import SYSTEM, TASK, Meter, Usage, calcs_in, grade, lookups_in, print_report, verify
from .kvartal import KvartalWorld
from .scripted import executor_policy, planner_policy, writer_policy

PLANNER = """Break the task into the shortest list of steps that will complete it. Each step must be something
one worker can do with these tools: find_company, get_financials, calculate. Name companies and quarters
explicitly in every step. Do not include writing the final report.

Task: {task}
{progress}
Reply with JSON only: {{"steps": ["..."], "note": "anything the report writer must know"}}"""

EXECUTOR = """Carry out the one step you are given, using the tools. Use only values from the notes or from tool
results. When the step is complete reply "Done." If it cannot be completed, reply "FAILED: " and the reason."""

WRITER = """Write the report for this task from the notes. Use only figures that appear in the notes.

Task: {task}
Planner's note: {note}

Known so far:
{notes}"""


@dataclass
class Outcome:
    report: str = ""
    plans: list[list[str]] = field(default_factory=list)
    log: list[Message] = field(default_factory=list)  # every message from every step, for the verifier
    usage: Usage = field(default_factory=Usage)


def notes_from(log: list[Message]) -> dict[str, Any]:
    """What the steps have established so far, in a form the next step can read."""
    found = [json.loads(m["content"]) for m in log if m["role"] == "tool" and m["name"] == "find_company" and not m.get("is_error")]
    return {
        "tickers": {c["name"]: c["ticker"] for matches in found for c in matches},
        "figures": {f"{t} {q}": list(v) for (t, q), v in lookups_in(log).items()},
        "calculations": calcs_in(log),
    }


def make_plan(planner: Model, task: str, progress: str = "") -> dict[str, Any]:
    return json.loads(planner.complete(PLANNER.format(task=task, progress=progress)).text)


def plan_and_execute(planner: Model, executor: Model, writer: Model, world: KvartalWorld, task: str,
                     max_replans: int = 2, verbose: bool = True) -> Outcome:
    out = Outcome()
    say = print if verbose else (lambda *a: None)
    plan = make_plan(planner, task)
    done: list[str] = []
    replans = 0
    while True:
        out.plans.append(plan["steps"])
        say(f"plan {len(out.plans)}:")
        for n, text in enumerate(plan["steps"], 1):
            say(f"  {n}. {text}")
        failure = ""
        for n, step in enumerate(plan["steps"], 1):
            brief = f"Step: {step}\n\nKnown so far:\n{json.dumps(notes_from(out.log))}"
            run = run_agent(executor, world.tools(), brief, system=EXECUTOR, max_steps=15)
            out.log += run.messages
            out.usage.tool_calls += len(run.steps)
            say(f"  step {n}: {len(run.steps)} tool calls -> {run.final}")
            if run.final.startswith("FAILED") or run.stop_reason != "final":
                failure = f"Step {n} ({step}) {run.final or 'ran out of steps'}"
                break
            done.append(step)
        if not failure:
            break
        if replans == max_replans:
            raise RuntimeError(f"gave up after {replans} re-plans: {failure}")
        replans += 1
        say("  -> re-planning")
        progress = "\nCompleted steps:\n" + "\n".join(f"- {s}" for s in done) + f"\n{failure}\nPlan only the remaining work.\n"
        plan = make_plan(planner, task, progress)
    notes = json.dumps(notes_from(out.log))
    out.report = writer.complete(WRITER.format(task=task, note=plan["note"], notes=notes), system=SYSTEM).text
    return out


def run_plan_execute(world: KvartalWorld, verbose: bool = True) -> Outcome:
    models = [Meter(get_model(ScriptedModel(p))) for p in (planner_policy, executor_policy, writer_policy)]
    out = plan_and_execute(*models, world, TASK, verbose=verbose)
    for m in models:
        out.usage.add(m)
    return out


def main() -> None:
    world = KvartalWorld(unfiled={("BRWL", "2026-Q3")})
    out = run_plan_execute(world)
    u = out.usage
    print(f"\nmodel calls: {u.model_calls} | tool calls: {u.tool_calls} | tokens in/out: {u.input_tokens}/{u.output_tokens}\n")
    print_report(out.report)
    right, total = grade(out.report, world)
    print(f"\ncells that match the filings: {right}/{total} | verifier problems: {len(verify(out.report, out.log))}")


if __name__ == "__main__":
    main()
