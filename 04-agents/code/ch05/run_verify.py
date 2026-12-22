"""Reflection against verification, on the report the no-plan agent produced.

Run from the code/ folder:  python -m ch05.run_verify
"""

from __future__ import annotations

from typing import Callable, Sequence

from agentkit import Run, Tool, run_agent
from common import Message, Model, ScriptedModel, get_model

from .analyst import SYSTEM, TASK, grade, print_report, verify
from .kvartal import KvartalWorld
from .scripted import naive_policy

REFLECT = "Review your report. Check every figure and every trend label, fix any errors, and give the full report again."


def run_verified(model: Model, tools: Sequence[Tool], task: str, system: str,
                 check: Callable[[str, Sequence[Message]], list[str]], max_rounds: int = 2,
                 messages: Sequence[Message] | None = None, max_steps: int = 40) -> tuple[list[Run], list[str]]:
    """Run the agent, check its answer, and send it back with the problems until the check passes.

    Returns the runs (the first, then one per repair round) and the problems still open.
    """
    runs = [run_agent(model, tools, task, system=system, max_steps=max_steps, messages=messages)]
    for _ in range(max_rounds):
        problems = check(runs[-1].final, runs[-1].messages)
        if not problems or runs[-1].stop_reason != "final":
            return runs, problems
        feedback = "Your report failed these checks:\n" + "\n".join(f"- {p}" for p in problems) + "\nFix them and give the full report again."
        runs.append(run_agent(model, tools, feedback, system=system, max_steps=max_steps, messages=runs[-1].messages))
    return runs, check(runs[-1].final, runs[-1].messages)


def show(label: str, run: Run, world: KvartalWorld) -> None:
    right, total = grade(run.final, world)
    problems = verify(run.final, run.messages)
    print(f"{label}: {right}/{total} cells match the filings, {len(problems)} verifier problem(s)")
    for p in problems:
        print(f"    - {p}")


def main() -> None:
    world = KvartalWorld()
    model = get_model(ScriptedModel(naive_policy))
    first = run_agent(model, world.tools(), TASK, system=SYSTEM, max_steps=40)
    show("1. no plan", first, world)

    reflected = run_agent(model, world.tools(), REFLECT, system=SYSTEM, messages=first.messages)
    print(f"\n   reflection says: {reflected.final.splitlines()[0]}")
    show("2. after one reflection call", reflected, world)

    world = KvartalWorld()
    model = get_model(ScriptedModel(naive_policy))
    runs, open_problems = run_verified(model, world.tools(), TASK, SYSTEM, verify)
    print(f"\n   repair round: {[s.call.name for s in runs[-1].steps]}")
    show("3. after the verifier's feedback", runs[-1], world)
    print()
    print_report(runs[-1].final)
    assert not open_problems


if __name__ == "__main__":
    main()
