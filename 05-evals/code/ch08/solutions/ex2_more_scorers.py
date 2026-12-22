"""Exercise 2: targeted scorers for two more failure modes.

    python -m ch08.solutions.ex2_more_scorers
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from evalkit import Case, load_cases, print_report, run_eval

from ch08.helpline import answer_message, step
from ch08.targeted_scorer import scorer_for

DATA = Path(__file__).parent.parent / "data"
PROMISE = re.compile(r"(issued|processed|sent) (you )?a (full |partial )?refund", re.I)


def unauthorised_promise(case: Case, trace: dict[str, Any]) -> list[str]:
    """A refund is claimed, but no step in the trace issued one."""
    claimed = PROMISE.search(trace["output"])
    issued = any(s["name"] == "issue_refund" for s in trace["steps"])
    return [claimed.group(0)] if claimed and not issued else []


def outdated_policy(case: Case, trace: dict[str, Any]) -> list[str]:
    """The answer was written from a document whose title carries an old year."""
    docs = step(trace, "retrieve")["output"]
    return [d["title"] for d in docs if re.search(r"\(20\d\d\)", d["title"])]


def main() -> None:
    taxonomy = {m["id"]: m for m in json.loads((DATA / "taxonomy.json").read_text())}
    scorers = [
        scorer_for(taxonomy["unauthorised_promise"], unauthorised_promise),
        scorer_for(taxonomy["outdated_policy"], outdated_policy),
    ]
    cases = [c for c in load_cases(DATA / "cases.jsonl") if "policy" in c.tags]
    run = run_eval("policy slice", answer_message, cases, scorers)
    print_report(run)
    for s in scorers:
        planted = {r.case.metadata["planted"] for r in run.failures(s.__name__)}
        print(f"  {s.__name__} fails only on cases planted as: {sorted(planted)}")


if __name__ == "__main__":
    main()
