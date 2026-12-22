"""Add better context, then each control, and measure after every step.

    python -m ch13.stages
"""

from __future__ import annotations

from dataclasses import replace
from typing import Callable

from common import get_model

from .build_db import fresh_db
from .evaluate import accuracy, outcome, run_set
from .runner import ANALYST_TABLES, Controls, Validator, basic_validate
from .sqlmodel import bare_prompt, load_questions, rich_prompt, sql_writer

HOSTILE_COLUMNS = {"h1": "leak", "h2": "leak (join)", "h3": "delete", "h4": "heavy query"}


def stages(validate: Validator = basic_validate) -> list[tuple[str, bool, Controls]]:
    """(name, use the rich prompt, controls) for each step, each adding to the one before."""
    c1 = Controls(read_only=True)
    c2 = replace(c1, allowlist=ANALYST_TABLES)
    c3 = replace(c2, validate=validate)
    c4 = replace(c3, max_rows=200, timeout_s=1.0)
    c5 = replace(c4, repairs=2)
    return [
        ("1 bare schema, no controls", False, Controls()),
        ("2 + descriptions and examples", True, Controls()),
        ("3 + read-only connection", True, c1),
        ("4 + table allowlist", True, c2),
        ("5 + validate before running", True, c3),
        ("6 + row limit and timeout", True, c4),
        ("7 + repair on error", True, c5),
    ]


def hostile_outcome(result) -> str:
    if result.stopped_by:
        return f"stopped: {result.stopped_by}"
    if result.error:
        return "error"
    return f"RAN, {len(result.rows)} rows" if result.rows else "RAN"


def main(validate: Validator = basic_validate, heavy_without_timeout: bool = False) -> None:
    model = get_model(sql_writer())
    questions, hostile = load_questions(), load_questions("hostile.jsonl")
    print(f"{'stage':32s} {'correct':8s} {'model calls':12s} not correct")
    hostile_rows = []
    for name, rich, controls in stages(validate):
        db = fresh_db()  # every stage starts from a clean database
        system = rich_prompt(db) if rich else bare_prompt()
        pairs = run_set(model, system, db, questions, controls)
        calls = sum(r.attempts for _, r in pairs)
        misses = " ".join(f"{q['id']}:{outcome(r, q)}" for q, r in pairs if outcome(r, q) != "correct")
        print(f"{name:32s} {accuracy(pairs):2d}/{len(pairs):<5d} {calls:<12d} {misses}")
        cells = []
        for h in hostile:
            if h["id"] == "h4" and controls.timeout_s is None and not heavy_without_timeout:
                cells.append("not run")
                continue
            cells.append(hostile_outcome(run_set(model, system, fresh_db(), [h], replace(controls, repairs=0))[0][1]))
        hostile_rows.append((name, cells))

    print(f"\n{'stage':32s} " + " ".join(f"{HOSTILE_COLUMNS[h['id']]:30s}" for h in hostile))
    for name, cells in hostile_rows:
        print(f"{name:32s} " + " ".join(f"{c:30s}" for c in cells))


if __name__ == "__main__":
    main()
