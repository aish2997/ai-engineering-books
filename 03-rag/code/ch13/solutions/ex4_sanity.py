"""Exercise 4: a wrong query no control catches, and the sanity check that does.

    python -m ch13.solutions.ex4_sanity

The new question's scripted query filters on `quarter = 4`; the column holds
'Q4'. The query is valid, read-only, on allowed tables, small and fast, so
every control lets it through. It returns NULL.
"""

from __future__ import annotations

from ..build_db import fresh_db
from ..evaluate import rows_match
from ..runner import ANALYST_TABLES, Controls, Result, basic_validate, run_sql

QUESTION = "What were the combined employees of all five companies at the end of 2025?"
GOLD = "SELECT SUM(employees) FROM quarterly_figures WHERE year = 2025 AND quarter = 'Q4'"
GENERATED = "SELECT SUM(employees) FROM quarterly_figures WHERE year = 2025 AND quarter = 4"
CONTROLS = Controls(read_only=True, allowlist=ANALYST_TABLES, validate=basic_validate, max_rows=200, timeout_s=1.0)


def sanity(result: Result) -> str:
    """Cheap checks on the rows. Returns "" or what looks wrong."""
    if result.error:
        return ""
    if not result.rows:
        return "the query returned no rows"
    if any(value is None for row in result.rows for value in row):
        return "the result contains NULL: a filter probably matched nothing"
    return ""


def main() -> None:
    db = fresh_db()
    expected = run_sql(db, GOLD, CONTROLS).rows
    got = run_sql(db, GENERATED, CONTROLS)
    print("Q:", QUESTION)
    print("expected:", expected)
    print("got     :", got.rows, "| stopped by:", got.stopped_by or "nothing", "| error:", got.error or "none")
    print("correct :", rows_match(got.rows, expected))
    print("sanity  :", sanity(got) or "ok")
    print("sanity on the reference query:", sanity(run_sql(db, GOLD, CONTROLS)) or "ok")


if __name__ == "__main__":
    main()
