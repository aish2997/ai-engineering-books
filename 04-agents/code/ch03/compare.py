"""Run the same four customer requests with both tool sets and compare.

    python -m ch03.compare            # the summary table
    python -m ch03.compare return     # full transcripts for one task, before and after
"""

from __future__ import annotations

import sys
from typing import Any

from agentkit import Run, Tool, print_run, run_agent
from common import estimate_tokens, get_model
from worlds.helpline import SYSTEM_PROMPT, HelplineWorld

from ch03.rest_tools import ShopApi
from ch03.scripted import TASKS, scripted_model
from ch03.tools import HelplineTools

# What the shop's systems should look like after each task, whatever the agent says.
EXPECTED: dict[str, dict[str, Any]] = {
    "return": {"refunds": [["A-1003", 58.23]]},
    "where": {},
    "cancel": {"status": {"A-1004": "cancelled"}},
    "monitor": {"refunds": [], "escalations": ["A-1007"]},
}


def outcome_ok(task: str, world: HelplineWorld) -> bool:
    """Compare the world after the run with the world we wanted."""
    want = HelplineWorld().snapshot()
    for key, value in EXPECTED[task].items():
        if isinstance(value, dict):
            want[key].update(value)
        else:
            want[key] = value
    return world.snapshot() == want


def run_task(task: str, which: str) -> tuple[Run, HelplineWorld, list[Tool]]:
    world = HelplineWorld()
    tools = ShopApi(world).tools() if which == "rest" else HelplineTools(world).tools()
    run = run_agent(get_model(scripted_model()), tools, TASKS[task], system=SYSTEM_PROMPT, max_steps=12)
    return run, world, tools


def result_tokens(run: Run) -> int:
    return sum(estimate_tokens(step.result) for step in run.steps)


def table() -> None:
    print(f"{'task':<9}{'tools':<7}{'calls':>6}{'errors':>8}{'result tokens':>15}{'input tokens':>14}   outcome")
    totals = {"rest": [0, 0, 0, 0, 0], "new": [0, 0, 0, 0, 0]}
    for task in TASKS:
        for which in ("rest", "new"):
            run, world, _ = run_task(task, which)
            errors = sum(step.is_error for step in run.steps)
            ok = outcome_ok(task, world)
            print(f"{task:<9}{which:<7}{len(run.steps):>6}{errors:>8}{result_tokens(run):>15}{run.input_tokens:>14}   {'correct' if ok else 'WRONG'}")
            for i, n in enumerate((len(run.steps), errors, result_tokens(run), run.input_tokens, int(ok))):
                totals[which][i] += n
    for which, (calls, errors, rtok, itok, ok) in totals.items():
        print(f"{'total':<9}{which:<7}{calls:>6}{errors:>8}{rtok:>15}{itok:>14}   {ok}/{len(TASKS)} correct")


def transcripts(task: str) -> None:
    for which, title in (("rest", "BEFORE: one tool per REST endpoint"), ("new", "AFTER: one tool per intent")):
        run, world, _ = run_task(task, which)
        print(f"--- {title} ---")
        print_run(run, width=150)
        print(f"world: refunds={world.snapshot()['refunds']} escalations={world.snapshot()['escalations']} "
              f"A-1004={world.orders['A-1004']['status']} -> {'correct' if outcome_ok(task, world) else 'WRONG'}")
        print()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        transcripts(sys.argv[1])
    else:
        table()
