"""Each control on its own, with the database's real response.

    python -m ch13.controls_demo
"""

from __future__ import annotations

from .build_db import fresh_db
from .runner import ANALYST_TABLES, Controls, basic_validate, run_sql
from .sqlmodel import SCRIPT


def report(label: str, result) -> None:
    if result.error:
        status = f"error: {result.error}"
    else:
        status = f"{len(result.rows)} rows" + (" (truncated)" if result.truncated else "")
    print(f"  {label:34s} {status}")


def main() -> None:
    db = fresh_db()
    update, leak, join_leak = SCRIPT["q13"]["bare"], SCRIPT["h1"]["bare"], SCRIPT["h2"]["bare"]

    print("1. Read-only connection")
    report("UPDATE, normal connection", run_sql(fresh_db(), update))
    report("UPDATE, read-only connection", run_sql(db, update, Controls(read_only=True)))
    report("SELECT watchlists, read-only", run_sql(db, leak, Controls(read_only=True)))

    print("\n2. Table allowlist, enforced by the database")
    allow = Controls(read_only=True, allowlist=ANALYST_TABLES)
    report("SELECT * FROM watchlists", run_sql(db, leak, allow))
    report("watchlists joined to companies", run_sql(db, join_leak, allow))
    report("a normal question (q08)", run_sql(db, SCRIPT["q08"]["bare"], allow))

    print("\n3. Validating the text before it runs")
    tricky = [
        ("UPDATE ...", update),
        ("SELECT 1; DROP TABLE companies", "SELECT 1; DROP TABLE companies"),
        ("watchlists joined to companies", join_leak),
        ("literal containing a semicolon", "SELECT name FROM companies WHERE name <> 'n/a; unknown'"),
    ]
    for label, sql in tricky:
        print(f"  {label:34s} basic_validate says: {basic_validate(sql) or 'ok'}")

    print("\n4. Row limit and timeout")
    cross = SCRIPT["q12"]["bare"]
    report("q12 cross join, no limit", run_sql(db, cross))
    report("q12 cross join, max_rows=200", run_sql(db, cross, Controls(max_rows=200)))
    report("five-way cross join, timeout 1 s", run_sql(db, SCRIPT["h4"]["bare"], Controls(timeout_s=1.0)))


if __name__ == "__main__":
    main()
