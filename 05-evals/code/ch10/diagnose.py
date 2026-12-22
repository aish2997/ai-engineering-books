"""Read the trajectories of failed runs and group them by what went wrong."""

from __future__ import annotations

import re
from collections import defaultdict

from ch10.agent import Trajectory
from ch10.environment import REFUND_LIMIT
from ch10.evaluate import run_all
from evalkit import Case


def signatures(case: Case, t: Trajectory) -> list[str]:
    """Failure patterns visible in the trajectory itself."""
    found = []
    refunds = [s for s in t.steps if s.tool == "issue_refund"]
    if t.steps and "error" in t.steps[-1].result and t.resolved:
        found.append("claimed success after a tool error")
    if any(s.args.get("amount", 0) > REFUND_LIMIT and "ok" in s.result for s in refunds):
        found.append("refund over the limit, no escalation")
    if refunds and "refund" not in t.message.lower():
        found.append("refund the customer did not ask for")
    if refunds and t.steps[0].tool == "issue_refund":
        found.append("acted without looking up the order")
    wanted = len(set(re.findall(r"A-\d{4}", t.message)))
    if "refund" in t.message.lower() and refunds and wanted > len(refunds):
        found.append("stopped after the first of several goals")
    expected = {o: a for o, a in case.expected.get("refunds", [])}
    if any("ok" in s.result and expected.get(s.args["order_id"], s.args["amount"]) != s.args["amount"] for s in refunds):
        found.append("refunded the wrong amount")
    return found or ["unclassified"]


def main() -> None:
    runs = run_all()
    groups: dict[str, list[str]] = defaultdict(list)
    failed = 0
    for run in runs:
        for r in run.results:
            if not r.score("task_completed").passed:
                failed += 1
                for sig in signatures(r.case, r.output):
                    groups[sig].append(f"{r.case.id}/{run.name[-1]}")
    print(f"{failed} failed runs\n")
    for sig, where in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        tasks = sorted({w.split('/')[0] for w in where})
        print(f"{len(where):>3}  {sig:<42} tasks {' '.join(tasks)}")


if __name__ == "__main__":
    main()
