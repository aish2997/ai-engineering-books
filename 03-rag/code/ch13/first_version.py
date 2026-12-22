"""Version 1: the bare schema in the prompt, and the query run with no controls.

    python -m ch13.first_version
"""

from __future__ import annotations

import sqlite3

from common import get_model

from .build_db import fresh_db
from .evaluate import accuracy, outcome, run_set
from .runner import Controls
from .sqlmodel import bare_prompt, load_questions, sql_writer


def show(rows: list, limit: int = 3) -> str:
    text = ", ".join(str(r if len(r) > 1 else r[0]) for r in rows[:limit])
    return text + (f", ... ({len(rows)} rows)" if len(rows) > limit else "")


def main() -> None:
    db = fresh_db()
    model = get_model(sql_writer())
    questions = load_questions()
    pairs = run_set(model, bare_prompt(), db, questions, Controls())

    print(f"{'id':4s} {'outcome':10s} result")
    for q, r in pairs:
        detail = r.error if r.error else show(r.rows) if r.rows else "(no rows)"
        print(f"{q['id']:4s} {outcome(r, q):10s} {detail}")
    print(f"\nexecution accuracy: {accuracy(pairs)}/{len(pairs)}")

    print("\nThree queries that ran without error and returned a wrong answer:")
    for q, r in pairs:
        if q["id"] in ("q03", "q07", "q10"):
            print(f"\n{q['id']}: {q['question']}\n  {r.sql}\n  got:      {show(r.rows, 5)}\n  expected: {show([tuple(x) for x in q['answer']], 5)}")

    conn = sqlite3.connect(db)
    print("\nKaldera's Q2 sales in the database after the run:",
          conn.execute("SELECT sales FROM quarterly_figures WHERE ticker = 'KALD' AND quarter = 'Q2'").fetchone()[0],
          "(the report says 327)")


if __name__ == "__main__":
    main()
