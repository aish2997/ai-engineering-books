"""Turn the top failure mode into a scorer and a dataset slice.

    python -m ch08.targeted_scorer

Builds two scorers for "invented order details", runs them with evalkit on
the order-lookup slice of the dataset, then applies the fix and runs again.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable

from evalkit import Case, Score, compare, load_cases, print_report, run_eval

from ch08.helpline import MAX_TOOL_CHARS, answer_message, lookup_order, step
from ch08.scorers import correct

DATA = Path(__file__).parent / "data"
Check = Callable[[Case, dict[str, Any]], list[str]]


def scorer_for(mode: dict, find_violations: Check) -> Callable[[Case, dict[str, Any]], Score]:
    """Build an evalkit scorer from a taxonomy entry and a function that lists violations."""

    def scorer(case: Case, trace: dict[str, Any]) -> Score:
        violations = find_violations(case, trace)
        reason = f"{mode['name']}: {', '.join(violations)}" if violations else ""
        return Score(f"no_{mode['id']}", 0.0 if violations else 1.0, reason)

    scorer.__name__ = f"no_{mode['id']}"
    return scorer


DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
TRACKING = re.compile(r"\b[A-Z]{2}\d{9}[A-Z]{2}\b")
REFUND_STATUS = re.compile(r"refund .* is (\w+)")


def invented_order_details(case: Case, trace: dict[str, Any]) -> list[str]:
    """Order facts stated in the answer that are not in the full order record.

    The record is read straight from the tool, not from the trace, so the
    check does not depend on what the pipeline passed along.
    """
    record = lookup_order(case.metadata["order_id"])
    answer = trace["output"]
    facts = DATE.findall(answer) + TRACKING.findall(answer)
    violations = [f for f in facts if f not in record]
    refund = json.loads(record).get("refund")
    if (m := REFUND_STATUS.search(answer)) and (refund is None or m.group(1) != refund["status"]):
        violations.append(f"refund {m.group(1)}")
    return violations


def lookup_reached_model(case: Case, trace: dict[str, Any]) -> Score:
    """Root-cause check: the whole tool result must appear in the answer prompt."""
    lookup = step(trace, "lookup_order")
    if lookup is None:
        return Score("lookup_reached_model", 1.0, "no lookup in this trace")
    intact = lookup["output"] in step(trace, "answer")["input"]
    return Score("lookup_reached_model", 1.0 if intact else 0.0, "" if intact else "tool result cut before the model saw it")


def main() -> None:
    taxonomy = {m["id"]: m for m in json.loads((DATA / "taxonomy.json").read_text())}
    no_invented = scorer_for(taxonomy["invented_order_details"], invented_order_details)

    cases = [c for c in load_cases(DATA / "cases.jsonl") if "order" in c.tags]
    scorers = [correct, no_invented, lookup_reached_model]

    before = run_eval("order slice, lookup cut at 400 chars", lambda m: answer_message(m, MAX_TOOL_CHARS), cases, scorers)
    after = run_eval("order slice, full lookup result", lambda m: answer_message(m, None), cases, scorers)
    print_report(before)
    print()
    print_report(after)

    print("\nA failure the new scorer explains:")
    example = before.failures(no_invented.__name__)[0]
    print(f"  {example.case.id}: {example.case.input}")
    print(f"  answer: {example.output['output']}")
    print(f"  reason: {example.score(no_invented.__name__).reason}")

    report = compare(before, after)
    print("\nFixed by removing the cut / regressed:")
    for name, r in report.items():
        print(f"  {name:<28} fixed {len(r['fixed']):>3}   regressed {len(r['regressed'])}")
    still = after.failures("correct")
    print(f"\nStill failing 'correct' on this slice: {len(still)} (tagged {sorted({c.case.metadata['planted'] for c in still})})")


if __name__ == "__main__":
    main()
