"""Run one task once and print the whole trajectory."""

from __future__ import annotations

import json
import sys

from ch10.agent import Trajectory, run_agent
from ch10.environment import DATA, OrderDB, Toolbox
from ch10.policy import scripted_policy
from common import get_model
from evalkit import load_cases


def print_trajectory(t: Trajectory) -> None:
    print(f"Customer: {t.message}")
    for n, step in enumerate(t.steps, start=1):
        print(f"  step {n}: {step.tool}({json.dumps(step.args)})")
        print(f"          -> {json.dumps(step.result)}")
    print(f"Agent: {t.final}")
    print(f"  self-reported resolved: {t.resolved}   stop: {t.stop_reason}")
    print(f"  tokens: {t.input_tokens} in, {t.output_tokens} out")


def main() -> None:
    task_id = sys.argv[1] if len(sys.argv) > 1 else "t03"
    trial = sys.argv[2] if len(sys.argv) > 2 else "1"
    case = next(c for c in load_cases(DATA / "tasks.jsonl") if c.id == task_id)
    db = OrderDB()
    before = db.snapshot()
    model = get_model(scripted_policy(f"{case.id}/{trial}"))
    trajectory = run_agent(model, Toolbox(db, case.input.get("faults")), case.input["message"])
    print_trajectory(trajectory)
    after = trajectory.end_state
    print("Database changes:")
    for key in before:
        if before[key] != after[key]:
            print(f"  {key}: {[x for x in after[key] if x not in before[key]] if isinstance(after[key], list) else {k: v for k, v in after[key].items() if before[key][k] != v}}")
    if before == after:
        print("  (none)")


if __name__ == "__main__":
    main()
