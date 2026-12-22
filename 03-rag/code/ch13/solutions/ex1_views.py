"""Exercise 1: vetted views as the only thing the model may query.

    python -m ch13.solutions.ex1_views

Two views carry the joins and the business definitions, so the model cannot
get them wrong. The sqlglot validator allows the views only; SQLite's
authorizer allows reads of the base tables only when they come through a view.
"""

from __future__ import annotations

import sqlite3

from ..build_db import fresh_db
from ..validate_sqlglot import validate

VIEWS = """
CREATE VIEW company_quarters AS
SELECT c.name AS company, c.currency, q.year, q.quarter,
       q.sales AS sales_m, q.operating_profit AS operating_profit_m,
       q.operating_margin AS margin_pct, q.gross_margin AS gross_margin_pct, q.employees
FROM quarterly_figures q JOIN companies c ON c.ticker = q.ticker;

CREATE VIEW company_segments AS
SELECT c.name AS company, c.currency, s.year, s.quarter, s.segment, s.sales AS segment_sales_m,
       ROUND(100.0 * s.sales / q.sales, 1) AS share_of_sales_pct
FROM segment_sales s
JOIN quarterly_figures q ON q.ticker = s.ticker AND q.year = s.year AND q.quarter = s.quarter
JOIN companies c ON c.ticker = s.ticker;
"""
ALLOWED_VIEWS = frozenset({"company_quarters", "company_segments"})


def connect_views_only(db) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)

    def authorizer(action, arg1, arg2, db_name, source):
        if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION):
            return sqlite3.SQLITE_OK
        # `source` is the view that caused this read, or None for a direct read.
        if action == sqlite3.SQLITE_READ and (arg1 in ALLOWED_VIEWS or source in ALLOWED_VIEWS):
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    conn.set_authorizer(authorizer)
    return conn


def main() -> None:
    db = fresh_db()
    setup = sqlite3.connect(db)
    setup.executescript(VIEWS)
    setup.close()
    conn = connect_views_only(db)
    queries = [
        "SELECT COUNT(*) FROM company_quarters WHERE year = 2025 AND margin_pct < 12",
        "SELECT share_of_sales_pct FROM company_segments WHERE company LIKE 'Brenna%' AND quarter = 'Q4' AND segment = 'Online'",
        "SELECT company, SUM(sales_m) FROM company_quarters WHERE year = 2025 GROUP BY company ORDER BY company",
        "SELECT SUM(sales) FROM quarterly_figures",
    ]
    for sql in queries:
        reason = validate(sql, allowed=ALLOWED_VIEWS)
        print(sql)
        if reason:
            print("  validator:", reason)
        try:
            print("  database :", conn.execute(sql).fetchall())
        except sqlite3.Error as exc:
            print("  database :", exc)


if __name__ == "__main__":
    main()
