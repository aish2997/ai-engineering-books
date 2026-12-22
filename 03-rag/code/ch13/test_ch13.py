"""Run from the code/ folder:  python -m pytest ch13 -q"""

import sqlite3

import pytest

from .build_db import fresh_db
from .evaluate import accuracy, run_set
from .runner import ANALYST_TABLES, Controls, basic_validate, run_sql
from .sqlmodel import bare_prompt, load_questions, rich_prompt, sql_writer
from .stages import stages


@pytest.fixture()
def db():
    return fresh_db()


def test_gold_sql_reproduces_the_stored_answers(db):
    conn = sqlite3.connect(db)
    for q in load_questions():
        if q["gold_sql"]:
            assert [list(r) for r in conn.execute(q["gold_sql"])] == q["answer"], q["id"]


def test_accuracy_at_each_stage():
    got = []
    for _, rich, controls in stages():
        db = fresh_db()
        system = rich_prompt(db) if rich else bare_prompt()
        got.append(accuracy(run_set(sql_writer(), system, db, load_questions(), controls)))
    assert got == [5, 10, 11, 11, 11, 11, 14]


def test_read_only_connection_refuses_a_write(db):
    result = run_sql(db, "DELETE FROM companies", Controls(read_only=True))
    assert result.stopped_by == "read-only connection"
    assert sqlite3.connect(db).execute("SELECT COUNT(*) FROM companies").fetchone() == (5,)


def test_allowlist_blocks_a_table_however_it_is_reached(db):
    controls = Controls(read_only=True, allowlist=ANALYST_TABLES)
    for sql in [
        "SELECT * FROM watchlists",
        "SELECT c.name, w.note FROM companies c, watchlists w",
        "WITH w AS (SELECT note FROM watchlists) SELECT * FROM w",
        "SELECT name FROM companies WHERE ticker IN (SELECT ticker FROM watchlists)",
    ]:
        assert run_sql(db, sql, controls).stopped_by == "allowlist", sql


def test_row_limit_marks_the_result_as_truncated(db):
    result = run_sql(db, "SELECT * FROM segment_sales", Controls(max_rows=10))
    assert len(result.rows) == 10 and result.truncated and not result.ok


def test_basic_validate():
    assert basic_validate("SELECT 1") == ""
    assert basic_validate("UPDATE companies SET name = 'x'")
    assert basic_validate("SELECT 1; DROP TABLE companies")


def test_sqlglot_validator():
    pytest.importorskip("sqlglot")
    from .validate_sqlglot import validate, with_limit

    assert validate("SELECT name FROM companies") == ""
    assert "watchlists" in validate("WITH w AS (SELECT note FROM watchlists) SELECT * FROM w")
    assert "UPDATE" in validate("UPDATE companies SET name = 'x'")
    assert validate("SELECT name FROM companies WHERE name <> 'a; b'") == ""
    assert with_limit("SELECT name FROM companies").endswith("LIMIT 200")
