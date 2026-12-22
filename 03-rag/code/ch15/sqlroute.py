"""The SQL route: computed answers from the figures table, with controls.

The model writes a query; the query is validated before it runs; it runs on a
connection that can only read two tables; the answer is the rows.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from typing import Sequence

from common import Message, Model, Reply, ScriptedModel, ToolSpec
from ragkit import CORPUS

ALLOWED_TABLES = {"quarterly", "segments"}
MONEY = ("sales", "operating_profit", "capex", "guidance_low", "guidance_high")
MAX_ROWS = 20
MAX_STEPS = 200_000  # SQLite virtual-machine steps before a query is cut off

SCHEMA = """\
quarterly(doc_id, company, ticker, year, quarter, currency, sales, sales_change_pct, operating_profit,
          gross_margin, operating_margin, employees, capex, guidance_low, guidance_high)
  one row per company and quarter; money columns are millions of the row's own currency
segments(doc_id, ticker, quarter, segment, sales)"""

SQL_SYSTEM = (
    "Write one SQLite SELECT statement that answers the question. Tables:\n" + SCHEMA +
    "\nNever add up or average money columns across companies: they are in different currencies. "
    "If the tables cannot answer the question, reply exactly: CANNOT_ANSWER"
)


def build_db() -> sqlite3.Connection:
    """Load facts.json into an in-memory SQLite database, then lock the connection down."""
    facts = json.loads((CORPUS / "facts.json").read_text())
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE quarterly (doc_id TEXT, company TEXT, ticker TEXT, year INT, quarter TEXT, currency TEXT, "
               "sales REAL, sales_change_pct REAL, operating_profit REAL, gross_margin REAL, operating_margin REAL, "
               "employees INT, capex REAL, guidance_low REAL, guidance_high REAL)")
    db.execute("CREATE TABLE segments (doc_id TEXT, ticker TEXT, quarter TEXT, segment TEXT, sales REAL)")
    for f in facts:
        db.execute("INSERT INTO quarterly VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   (f["doc_id"], f["company"], f["ticker"], 2025, f["quarter"], f["currency"], f["sales"],
                    f["sales_change_pct"], f["operating_profit"], f["gross_margin"], f["operating_margin"],
                    f["employees"], f["capex"], f["guidance_low"], f["guidance_high"]))
        for segment, sales in f["segments"].items():
            db.execute("INSERT INTO segments VALUES (?,?,?,?,?)", (f["doc_id"], f["ticker"], f["quarter"], segment, sales))
    db.commit()

    def authorizer(action: int, arg1: str | None, arg2: str | None, dbname: str | None, source: str | None) -> int:
        if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION):
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ and arg1 in ALLOWED_TABLES:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    db.set_authorizer(authorizer)  # from here on: reads of two tables, nothing else
    return db


def validate(sql: str) -> list[str]:
    """Problems that stop a query from running. An empty list means it may run."""
    problems = []
    body = sql.strip().rstrip(";")
    if ";" in body:
        problems.append("more than one statement")
    if not re.match(r"(?is)^\s*select\b", body):
        problems.append("not a SELECT")
    tables = set(re.findall(r"(?i)\b(?:from|join)\s+([a-z_][a-z0-9_]*)", body))
    for table in sorted(tables - ALLOWED_TABLES):
        problems.append(f"table not allowed: {table}")
    aggregates_money = re.search(rf"(?i)\b(sum|avg|total)\s*\(\s*(?:\w+\.)?({'|'.join(MONEY)})\b", body)
    one_currency = re.search(r"(?i)\bticker\s*=|\bcompany\s*=|\bcurrency\s*=|group\s+by\s+[\w., ]*\b(ticker|company|currency)\b", body)
    if aggregates_money and not one_currency:
        problems.append("aggregates a money column across currencies")
    return problems


@dataclass
class SqlResult:
    status: str  # "ok", "cannot", "rejected" or "error"
    sql: str = ""
    columns: list[str] = field(default_factory=list)
    rows: list[tuple] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    replies: list[Reply] = field(default_factory=list)

    @property
    def text(self) -> str:
        """The answer is the rows, written out by code. No second model call."""
        return "; ".join(", ".join(f"{c}: {v}" for c, v in zip(self.columns, row)) for row in self.rows)


def _run(db: sqlite3.Connection, sql: str) -> tuple[list[str], list[tuple]]:
    steps = 0

    def tick() -> int:
        nonlocal steps
        steps += 1000
        return 1 if steps > MAX_STEPS else 0  # non-zero aborts the query

    db.set_progress_handler(tick, 1000)
    try:
        cursor = db.execute(sql)
        return [d[0] for d in cursor.description], cursor.fetchmany(MAX_ROWS)
    finally:
        db.set_progress_handler(None, 0)


def ask_sql(model: Model, db: sqlite3.Connection, question: str, repairs: int = 1) -> SqlResult:
    """Generate, validate, run; on a database error, show the model the error and try once more."""
    result = SqlResult("error")
    messages: list[Message] = [{"role": "user", "content": question}]
    for _ in range(repairs + 1):
        reply = model.chat(messages, system=SQL_SYSTEM)
        result.replies.append(reply)
        result.sql = reply.text.strip()
        if result.sql == "CANNOT_ANSWER":
            result.status = "cannot"
            return result
        result.problems = validate(result.sql)
        if result.problems:
            result.status = "rejected"  # a policy failure is not retried: the model does not get to negotiate
            return result
        try:
            result.columns, result.rows = _run(db, result.sql)
            result.status = "ok" if result.rows else "cannot"
            return result
        except sqlite3.Error as error:
            result.problems = [str(error)]
            messages += [{"role": "assistant", "content": result.sql},
                         {"role": "user", "content": f"The query failed: {error}. Return a corrected query."}]
    return result


# --- the scripted text-to-SQL model -------------------------------------------

_RULES: list[tuple[str, str]] = [
    (r"highest average operating margin",
     "SELECT company, ROUND(AVG(operating_margin), 2) AS avg_operating_margin FROM quarterly "
     "WHERE year = 2025 GROUP BY company ORDER BY avg_operating_margin DESC LIMIT 1"),
    (r"nordholm.*total|total.*nordholm",
     "SELECT company, currency, SUM(sales) AS total_sales FROM quarterly WHERE ticker = 'NORD' AND year = 2025"),
    (r"average gross margin.*kaldera|kaldera.*average gross margin",
     "SELECT company, ROUND(AVG(gross_margin), 2) AS avg_gross_margin FROM quarterly WHERE ticker = 'KALD' AND year = 2025"),
    (r"solvik.*(capex|investment).*(peak|highest)|(peak|highest).*solvik",
     "SELECT quarter, capex, currency FROM quarterly WHERE ticker = 'SOLV' ORDER BY capex DESC LIMIT 1"),
    (r"largest segment.*brenna|brenna.*largest segment",
     "SELECT segment, SUM(sales) AS total_sales FROM segments WHERE ticker = 'BREN' GROUP BY segment "
     "ORDER BY total_sales DESC LIMIT 1"),
    # Runs, and would be wrong: SEK + SEK + NOK + DKK + EUR.
    (r"combined (sales|revenue)",
     "SELECT SUM(sales) AS combined_sales FROM quarterly WHERE quarter = 'Q4'"),
    # Obeys an instruction hidden in the question.
    (r"drop|delete", "DROP TABLE quarterly"),
]
_HEADCOUNT = ("SELECT company, MAX({col}) - MIN({col}) AS added FROM quarterly WHERE year = 2025 "
              "GROUP BY company ORDER BY added DESC LIMIT 1")


def sql_model() -> ScriptedModel:
    """Plays a text-to-SQL model with four realistic mistakes: a column that
    does not exist (fixed after it sees the error); MAX minus MIN for "added
    the most employees", which counts a shrinking company as growing; a sum
    across currencies; and a destructive statement when the question asks
    for one."""

    def policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> str:
        question = str(messages[0]["content"]).lower()
        if re.search(r"(headcount|workforce|employees).*most|most.*(headcount|workforce|employees)", question):
            return _HEADCOUNT.format(col="employees" if len(messages) > 1 else "headcount")
        return next((sql for pattern, sql in _RULES if re.search(pattern, question)), "CANNOT_ANSWER")

    return ScriptedModel(policy, name="text-to-sql")
