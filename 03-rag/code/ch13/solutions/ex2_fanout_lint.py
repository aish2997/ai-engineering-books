"""Exercise 2: a lint that catches the fan-out join before it runs.

    python -m ch13.solutions.ex2_fanout_lint

Rule: a SELECT that joins `segment_sales` (three rows per company-quarter) to
`quarterly_figures` (one row) must not SUM, AVG or COUNT a quarterly_figures
column, because every quarterly row is repeated three times.
"""

from __future__ import annotations

import sqlglot
from sqlglot import exp

from ..sqlmodel import SCRIPT

COARSE, FINE = "quarterly_figures", "segment_sales"


def fanout(sql: str) -> str:
    tree = sqlglot.parse_one(sql, read="sqlite")
    for select in tree.find_all(exp.Select):
        # Only the tables joined in this SELECT, not those in its subqueries.
        sources = [select.args["from_"].this] + [j.this for j in select.args.get("joins") or []] if select.args.get("from_") else []
        alias_of = {s.alias_or_name: s.name for s in sources if isinstance(s, exp.Table)}
        if not {COARSE, FINE} <= set(alias_of.values()):
            continue
        for agg in select.find_all(exp.Sum, exp.Avg, exp.Count):
            if isinstance(agg.this, exp.Distinct):
                continue
            for column in agg.find_all(exp.Column):
                if alias_of.get(column.table) == COARSE:
                    return f"{agg.sql()} repeats each {COARSE} row once per segment; aggregate before joining"
    return ""


def main() -> None:
    for qid, variant in [("q03", "bare"), ("q03", "rich"), ("q07", "rich"), ("q01", "bare")]:
        print(f"{qid} {variant:5s} {fanout(SCRIPT[qid][variant]) or 'ok'}")


if __name__ == "__main__":
    main()
