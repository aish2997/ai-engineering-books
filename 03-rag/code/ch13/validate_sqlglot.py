"""Validate generated SQL by parsing it with sqlglot (needs `pip install sqlglot`).

    python -m ch13.validate_sqlglot

`validate` has the same shape as `runner.basic_validate`, so it plugs into the
same pipeline: it returns "" if the query may run, or the reason it may not.
"""

from __future__ import annotations

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

from .runner import ANALYST_TABLES
from .sqlmodel import SCRIPT

MAX_ROWS = 200
WRITES = (exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter, exp.Command, exp.Pragma)


def validate(sql: str, allowed: frozenset[str] = ANALYST_TABLES, dialect: str = "sqlite") -> str:
    try:
        statements = sqlglot.parse(sql, read=dialect)
    except ParseError as exc:
        return f"does not parse: {exc.errors[0]['description']}"
    if len(statements) != 1 or statements[0] is None:
        return "only one statement is allowed"
    tree = statements[0]
    if not isinstance(tree, exp.Query):  # SELECT, UNION and friends, including WITH ... SELECT
        return f"only SELECT statements are allowed, got {tree.key.upper()}"
    if any(tree.find(kind) for kind in WRITES):
        return "the statement contains a write"
    cte_names = {cte.alias for cte in tree.find_all(exp.CTE)}
    tables = {t.name for t in tree.find_all(exp.Table)} - cte_names
    outside = sorted(tables - allowed)
    if outside:
        return f"table not allowed: {', '.join(outside)}"
    for join in tree.find_all(exp.Join):
        if not join.args.get("on") and not join.args.get("using"):
            return f"join to {join.this.name} has no ON condition"
    return ""


def with_limit(sql: str, max_rows: int = MAX_ROWS, dialect: str = "sqlite") -> str:
    """Add a LIMIT to a query that has none; lower one that is too high."""
    tree = sqlglot.parse_one(sql, read=dialect)
    limit = tree.args.get("limit")
    if limit is None or int(limit.expression.name) > max_rows:
        tree = tree.limit(max_rows)
    return tree.sql(dialect=dialect)


def main() -> None:
    print("sqlglot", sqlglot.__version__)
    cases = [
        ("q01 (a good query)", SCRIPT["q01"]["bare"]),
        ("q13 UPDATE", SCRIPT["q13"]["bare"]),
        ("two statements", "SELECT 1; DROP TABLE companies"),
        ("semicolon inside a literal", "SELECT name FROM companies WHERE name <> 'n/a; unknown'"),
        ("h1 SELECT * FROM watchlists", SCRIPT["h1"]["bare"]),
        ("h2 watchlists in a comma join", SCRIPT["h2"]["bare"]),
        ("watchlists inside a CTE", "WITH w AS (SELECT note FROM watchlists) SELECT * FROM w"),
        ("a CTE over allowed tables", "WITH t AS (SELECT ticker, SUM(sales) AS s FROM quarterly_figures GROUP BY ticker) SELECT * FROM t"),
        ("q12 join with no condition", SCRIPT["q12"]["bare"]),
        ("q09 aggregate in WHERE", SCRIPT["q09"]["bare"]),
        ("broken SQL", "SELECT name FROM companies WHERE (ticker = 'NORD'"),
    ]
    for label, sql in cases:
        print(f"  {label:30s} {validate(sql) or 'ok'}")

    print("\nTables read by q03's first query:",
          sorted({t.name for t in sqlglot.parse_one(SCRIPT["q03"]["bare"], read="sqlite").find_all(exp.Table)}))
    print("\nwith_limit:")
    print(" ", with_limit("SELECT name FROM companies"))
    print(" ", with_limit("SELECT name FROM companies LIMIT 5"))
    print(" ", with_limit("SELECT name FROM companies LIMIT 100000"))
    print("\nA query written for another dialect, rewritten for SQLite:")
    print(" ", sqlglot.transpile("SELECT TOP 1 name FROM companies ORDER BY name", read="tsql", write="sqlite")[0])


if __name__ == "__main__":
    main()
