"""Exercise 3: a weekly report from the audit trail: who decided what, and how long requests waited.

Run from the code/ folder:  python -m ch12.solutions.ex3_audit_report
"""

import shutil
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from statistics import median

from .. import store
from ..agent import TASKS, helpline_model
from ..gate import PER_ORDER
from ..loop import Decision, decide, start

T0 = datetime(2026, 11, 2, 9, 0)


def make_history() -> None:
    """Five runs and their decisions, so there is something to report on."""
    plan = [("monitor", Decision("approve", by="dana"), 146), ("headphones", Decision("edit", by="dana", note="fee", changes={"amount": 152.15}), 143),
            ("tablet", Decision("reject", by="lee", note="Cancel it instead."), 12), ("split", Decision("approve", by="lee"), 1),
            ("monitor", Decision("timeout"), 24 * 60)]
    for i, (task, decision, wait_minutes) in enumerate(plan):
        asked = T0 + timedelta(minutes=7 * i)
        start(TASKS[task], helpline_model(), store.load_world(), PER_ORDER, asked)
        decide(f"run-{i + 1:04d}", decision, helpline_model(), PER_ORDER, asked + timedelta(minutes=wait_minutes))


def report() -> None:
    asked_at: dict[str, datetime] = {}
    by_actor: dict[str, Counter] = defaultdict(Counter)
    waits: dict[str, list[float]] = defaultdict(list)
    for e in store.read_audit():
        at = datetime.fromisoformat(e["at"])
        if e["event"] == "approval_requested":
            asked_at[e["request"]] = at
        elif e["event"].startswith("decision_"):
            action = e["event"].removeprefix("decision_")
            by_actor[e["actor"]][action] += 1
            waits[e["actor"]].append((at - asked_at[e["request"]]).total_seconds() / 60)
    print(f"{len(asked_at)} approval requests")
    for actor, counts in sorted(by_actor.items()):
        print(f"  {actor:<7} {dict(counts)}  median wait {median(waits[actor]):.0f} min")
    fast = [(a, w) for a, ws in waits.items() if a != "system" for w in ws if w < 2]
    print(f"decisions made in under 2 minutes (worth a second look): {fast}")


def main() -> None:
    shutil.rmtree(store.VAR, ignore_errors=True)
    make_history()
    report()
    shutil.rmtree(store.VAR, ignore_errors=True)


if __name__ == "__main__":
    main()
