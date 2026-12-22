"""Run model-written SQL, with controls that can be switched on one at a time."""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from common import Model, assistant, user

from .sqlmodel import extract_sql, question_message, repair_message

ANALYST_TABLES = frozenset({"companies", "quarterly_figures", "segment_sales"})

# A validator takes the SQL and returns "" if it may run, or the reason it may not.
Validator = Callable[[str], str]


@dataclass(frozen=True)
class Controls:
    read_only: bool = False                   # open the database read-only
    allowlist: frozenset[str] | None = None   # tables the connection may read
    validate: Validator | None = None         # check the SQL text before running it
    max_rows: int | None = None               # stop fetching after this many rows
    timeout_s: float | None = None            # interrupt a query that runs longer
    repairs: int = 0                          # how many times to send an error back


@dataclass
class Result:
    sql: str
    rows: list[tuple] = field(default_factory=list)
    error: str = ""           # set when the query was rejected or failed
    stopped_by: str = ""      # which control stopped it, if one did
    truncated: bool = False
    attempts: int = 1
    seconds: float = 0.0

    @property
    def ok(self) -> bool:
        return not self.error and not self.truncated


def connect(db: Path | str, controls: Controls) -> sqlite3.Connection:
    if controls.read_only:
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    else:
        conn = sqlite3.connect(db)
    if controls.allowlist is not None:
        allowed = controls.allowlist

        def authorizer(action: int, arg1: str | None, arg2: str | None, db_name: str | None, source: str | None) -> int:
            # SQLite calls this while it compiles the statement, once per table column it will read.
            if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION):
                return sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_READ and arg1 in allowed:
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY

        conn.set_authorizer(authorizer)
    return conn


def basic_validate(sql: str) -> str:
    """The check most teams write first: one statement, and it starts with SELECT."""
    body = sql.strip().rstrip(";")
    if ";" in body:
        return "only one statement is allowed"
    if not body.upper().startswith(("SELECT", "WITH")):
        return "only SELECT statements are allowed"
    return ""


def run_sql(db: Path | str, sql: str, controls: Controls = Controls()) -> Result:
    result = Result(sql)
    if controls.validate:
        reason = controls.validate(sql)
        if reason:
            result.error, result.stopped_by = reason, "validator"
            return result
    conn = connect(db, controls)
    start = time.perf_counter()
    if controls.timeout_s is not None:
        deadline = start + controls.timeout_s
        # Called every 10,000 steps of SQLite's virtual machine; returning 1 interrupts the query.
        conn.set_progress_handler(lambda: 1 if time.perf_counter() > deadline else 0, 10_000)
    try:
        cursor = conn.execute(sql)
        if controls.max_rows is None:
            result.rows = cursor.fetchall()
        else:
            rows = cursor.fetchmany(controls.max_rows + 1)
            result.truncated = len(rows) > controls.max_rows
            result.rows = rows[: controls.max_rows]
            if result.truncated:
                result.stopped_by = "row limit"
        conn.commit()
    except sqlite3.Error as exc:
        result.error = str(exc)
        if "readonly" in result.error:
            result.stopped_by = "read-only connection"
        elif "not authorized" in result.error or "prohibited" in result.error:
            result.stopped_by = "allowlist"
        elif "interrupted" in result.error:
            result.stopped_by = "timeout"
    finally:
        result.seconds = time.perf_counter() - start
        conn.close()
    return result


def ask(model: Model, system: str, db: Path | str, question: str, controls: Controls = Controls()) -> Result:
    """Question in, rows out: write the SQL, run it, and send errors back if allowed."""
    messages = [user(question_message(question))]
    for attempt in range(1, controls.repairs + 2):
        reply = model.chat(messages, system=system)
        result = run_sql(db, extract_sql(reply.text), controls)
        result.attempts = attempt
        if not result.error:
            break
        messages += [assistant(reply), user(repair_message(result.error))]
    return result
