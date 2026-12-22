"""Exercise 3: refuse to rank or add up money across companies that report in different currencies.

    python -m ch13.solutions.ex3_currency_guard

Rule: if a SELECT orders by or aggregates a money column, it must either
restrict the rows to one company or group by company.
"""

from __future__ import annotations

import sqlglot
from sqlglot import exp

from common import get_model

from ..build_db import fresh_db
from ..evaluate import accuracy, outcome, run_set
from ..runner import ANALYST_TABLES, Controls
from ..sqlmodel import load_questions, rich_prompt, sql_writer
from ..validate_sqlglot import validate

MONEY = {"sales", "operating_profit", "capex"}
COMPANY = {"ticker", "name"}


def currency_guard(sql: str) -> str:
    tree = sqlglot.parse_one(sql, read="sqlite")
    for select in tree.find_all(exp.Select):
        order = select.args.get("order")
        ranked = [c.name for c in order.find_all(exp.Column)] if order else []
        # Aggregates that belong to this SELECT, not to a subquery inside it.
        ranked += [c.name for agg in select.find_all(exp.AggFunc) if agg.find_ancestor(exp.Select) is select
                   for c in agg.find_all(exp.Column)]
        if not MONEY & set(ranked):
            continue
        where = select.args.get("where")
        one_company = where is not None and any(
            c.name in COMPANY for cond in where.find_all(exp.EQ, exp.Like) for c in cond.find_all(exp.Column))
        group = select.args.get("group")
        by_company = group is not None and any(c.name in COMPANY for c in group.find_all(exp.Column))
        if not (one_company or by_company):
            return "compares amounts across companies that report in different currencies; convert first or ask per company"
    return ""


def validate_all(sql: str) -> str:
    return validate(sql) or currency_guard(sql)


def main() -> None:
    db = fresh_db()
    controls = Controls(read_only=True, allowlist=ANALYST_TABLES, validate=validate_all, max_rows=200, timeout_s=1.0, repairs=2)
    pairs = run_set(get_model(sql_writer()), rich_prompt(db), db, load_questions(), controls)
    for q, r in pairs:
        if r.stopped_by or outcome(r, q) != "correct":
            print(q["id"], outcome(r, q), "-", r.error or r.rows[:2])
    print(f"execution accuracy: {accuracy(pairs)}/{len(pairs)}")


if __name__ == "__main__":
    main()
