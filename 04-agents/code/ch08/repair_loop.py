"""Buildr writes code, runs it in the sandbox, and repairs it from the errors.

Run from the code/ folder:  python -m ch08.repair_loop
"""

from __future__ import annotations

from agentkit import Run, run_agent
from common import get_model

from .buildr import SYSTEM_PROMPT, TASK, BuildrWorld, buildr_model
from .sandbox import Limits, LocalSandbox


def show(run: Run) -> None:
    for step in run.steps:
        args = step.call.args
        target = args.get("path") or ("<snippet>" if "code" in args else "")
        print(f"{step.index:>2}. {step.call.name}({target})")
        if step.call.name in ("run_tests", "run_python") or step.is_error:
            for line in step.result.splitlines():
                print(f"      {line}")
    print(f"\nfinal: {run.final}")
    print(f"model calls: {run.model_calls} | tool calls: {len(run.steps)} | stop: {run.stop_reason}")


def main() -> None:
    with LocalSandbox(Limits(cpu_seconds=30, file_mb=4)) as sandbox:
        world = BuildrWorld(sandbox)
        run = run_agent(get_model(buildr_model()), world.tools(), TASK, system=SYSTEM_PROMPT, max_steps=20)
        show(run)
        print("files in the sandbox:", ", ".join(f for f in sandbox.list_files() if not f.endswith("__init__.py")))


if __name__ == "__main__":
    main()
