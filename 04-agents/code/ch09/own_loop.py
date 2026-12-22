"""Version 1: the Helpline agent on the book's own loop (agentkit).

Run from the code/ folder:  python -m ch09.own_loop
"""

from __future__ import annotations

from agentkit import run_agent, tool
from ch09.helpline_case import SYSTEM_PROMPT, Outcome, make_tools, run_all, scripted_model
from worlds.helpline import HelplineWorld


def run(task: str, world: HelplineWorld) -> Outcome:
    tools = [tool(fn) for fn in make_tools(world)]
    result = run_agent(scripted_model(), tools, task, system=SYSTEM_PROMPT, max_steps=8)
    calls = [(s.call.name, s.call.args, s.is_error) for s in result.steps]
    return Outcome(calls=calls, final=result.final)


if __name__ == "__main__":
    run_all(run)
