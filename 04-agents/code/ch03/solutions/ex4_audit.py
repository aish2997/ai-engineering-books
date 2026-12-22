"""Exercise 4: a transcript linter. It reads runs and flags the tool problems this chapter describes.

    python -m ch03.solutions.ex4_audit
"""

from __future__ import annotations

import re

from agentkit import Run
from common import estimate_tokens

from ch03.compare import TASKS, run_task

ACTION_WORDS = ("call ", "use ", "expected", "must be", "try ", "check ", "its items are", "ids look like")


def audit(run: Run, max_result_tokens: int = 150) -> list[str]:
    findings: list[str] = []
    for step in run.steps:
        if step.is_error and not any(word in step.result.lower() for word in ACTION_WORDS):
            findings.append(f"step {step.index}: error gives the model nothing to act on: {step.result!r}")
        if not step.is_error and estimate_tokens(step.result) > max_result_tokens:
            findings.append(f"step {step.index}: {step.call.name} returned about {estimate_tokens(step.result)} tokens")
    names = run.tool_names()
    for i in range(len(names) - 1):
        if names[i] == names[i + 1] and not run.steps[i].is_error and (i == 0 or names[i - 1] != names[i]):
            findings.append(f"step {i + 1}: {names[i]} called repeatedly; is the model paging or searching by hand?")
    seen = " ".join(step.result for step in run.steps)
    for amount in re.findall(r"\$(\d+\.\d\d)", run.final):
        if amount not in seen and amount.rstrip("0").rstrip(".") not in seen:
            findings.append(f"final answer states ${amount}, which no tool result contains")
    return findings


if __name__ == "__main__":
    for which in ("rest", "new"):
        print(f"== {which} tools ==")
        for task in TASKS:
            run, _, _ = run_task(task, which)
            findings = audit(run)
            print(f"{task}: {len(findings)} finding(s)")
            for line in findings:
                print("   ", line[:150])
