"""The text-to-SQL step: the prompts, and an offline model that writes SQL.

`sql_writer()` is scripted. For each known question it returns the query a
model plausibly writes, including the mistakes this chapter is about. Which
query it returns depends on what the prompt contains:

* with the bare schema prompt it makes five mistakes that better context fixes;
* with the fuller prompt (`RICH_SCHEMA`) those five go away;
* three mistakes survive either prompt, and are fixed only when the error is
  sent back to it (a "repair" turn);
* one mistake (comparing amounts in different currencies) is never fixed.

With AIBOOK_LIVE=1 `get_model` swaps in a real model and the same prompts.
"""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path
from typing import Sequence

from common import Message, ScriptedModel, ToolSpec

DATA = Path(__file__).parent / "data"

INSTRUCTIONS = (
    "You write SQL for a SQLite database of company figures. "
    "Reply with one SELECT statement and nothing else.\n\n"
)

# Version 1: what you get by pasting the CREATE TABLE column lists.
BARE_SCHEMA = """Tables:
companies(ticker, name, currency)
quarterly_figures(ticker, year, quarter, sales, sales_change_pct, operating_profit, gross_margin, operating_margin, employees, capex)
segment_sales(ticker, year, quarter, segment, sales)
"""

# Version 2: descriptions, grain, units, dialect notes and examples.
RICH_NOTES = """Notes on the schema:
- companies: one row per company. `name` is the full legal name; match it with LIKE.
- quarterly_figures: one row per company per quarter (20 rows). `quarter` is 'Q1'..'Q4'.
  `sales`, `operating_profit` and `capex` are millions of the company's own currency, stored as integers.
  `gross_margin` and `operating_margin` are percentages, e.g. 11.2. When a user says "margin" with
  no qualifier, Kvartal's analysts mean `operating_margin`.
  `sales_change_pct` is the change from the previous quarter and is NULL for Q1.
  `employees` is the headcount at the end of the quarter.
- segment_sales: one row per company per quarter per segment (60 rows), three segments per company.
  Its `sales` add up to quarterly_figures.sales. Joining it to quarterly_figures repeats each
  quarterly row three times: never SUM a quarterly_figures column across that join.
- Every join needs an ON condition on ticker (and on year and quarter between the two figure tables).
- SQLite dialect: integer / integer truncates, so multiply by 100.0 for percentages. Use LIMIT, not TOP.
"""

EXAMPLES = """Examples:
Q: What was Brenna's gross margin in each quarter of 2025?
SQL: SELECT q.quarter, q.gross_margin FROM quarterly_figures q JOIN companies c ON c.ticker = q.ticker WHERE c.name LIKE 'Brenna%' AND q.year = 2025 ORDER BY q.quarter
Q: What share of Solvik's Q1 2025 revenue came from Solar?
SQL: SELECT ROUND(100.0 * s.sales / q.sales, 1) FROM segment_sales s JOIN quarterly_figures q ON q.ticker = s.ticker AND q.year = s.year AND q.quarter = s.quarter JOIN companies c ON c.ticker = s.ticker WHERE c.name LIKE 'Solvik%' AND s.year = 2025 AND s.quarter = 'Q1' AND s.segment = 'Solar'
Q: How many employees did each company have on average in 2025?
SQL: SELECT c.name, ROUND(AVG(q.employees)) FROM quarterly_figures q JOIN companies c ON c.ticker = q.ticker WHERE q.year = 2025 GROUP BY c.name
"""


def sample_values(db: Path | str) -> str:
    """Distinct values of the text columns, read from the database itself."""
    conn = sqlite3.connect(db)
    lines = ["Sample values:"]
    for table, column in [("companies", "name"), ("companies", "currency"), ("quarterly_figures", "quarter"), ("segment_sales", "segment")]:
        values = [repr(v) for (v,) in conn.execute(f"SELECT DISTINCT {column} FROM {table} ORDER BY 1")]
        lines.append(f"- {table}.{column}: {', '.join(values)}")
    conn.close()
    return "\n".join(lines) + "\n"


def bare_prompt() -> str:
    return INSTRUCTIONS + BARE_SCHEMA


def rich_prompt(db: Path | str) -> str:
    return INSTRUCTIONS + BARE_SCHEMA + "\n" + RICH_NOTES + "\n" + sample_values(db) + "\n" + EXAMPLES


def question_message(question: str) -> str:
    return f"Question: {question}"


def repair_message(error: str) -> str:
    return f"That query was not run or failed: {error}\nWrite a corrected SELECT statement."


def extract_sql(text: str) -> str:
    """A real model sometimes wraps its SQL in a code fence. Take what is inside."""
    fenced = re.search(r"```(?:sql)?\s*(.*?)```", text, re.S)
    return (fenced.group(1) if fenced else text).strip()


# --- the scripted model -------------------------------------------------------

_J = "FROM quarterly_figures q JOIN companies c ON c.ticker = q.ticker"

# For each question id: the query written from the bare prompt, from the rich
# prompt (absent means "same as bare"), and after an error is sent back.
SCRIPT: dict[str, dict[str, str]] = {
    "q01": {"bare": f"SELECT c.name, ROUND(AVG(q.operating_margin), 2) AS avg_margin {_J} WHERE q.year = 2025 GROUP BY c.name ORDER BY avg_margin DESC LIMIT 1"},
    "q02": {  # wrong literal: no company is called exactly 'Nordholm'
        "bare": f"SELECT SUM(q.sales) AS total_sales {_J} WHERE c.name = 'Nordholm' AND q.year = 2025",
        "rich": f"SELECT SUM(q.sales) AS total_sales {_J} WHERE c.name LIKE 'Nordholm%' AND q.year = 2025",
    },
    "q03": {  # fan-out: the join to segment_sales repeats every quarterly row three times
        "bare": "SELECT c.name, SUM(q.sales) AS total_sales, COUNT(DISTINCT s.segment) AS segments FROM companies c "
                "JOIN quarterly_figures q ON q.ticker = c.ticker JOIN segment_sales s ON s.ticker = q.ticker AND s.quarter = q.quarter "
                "WHERE q.year = 2025 GROUP BY c.name ORDER BY c.name",
        "rich": "SELECT c.name, (SELECT SUM(q.sales) FROM quarterly_figures q WHERE q.ticker = c.ticker AND q.year = 2025) AS total_sales, "
                "(SELECT COUNT(DISTINCT s.segment) FROM segment_sales s WHERE s.ticker = c.ticker AND s.year = 2025) AS segments "
                "FROM companies c ORDER BY c.name",
    },
    "q04": {"bare": f"SELECT c.name, ROUND(AVG(q.gross_margin), 2) AS avg_gross_margin {_J} WHERE q.year = 2025 GROUP BY c.name ORDER BY avg_gross_margin DESC"},
    "q05": {"bare": f"SELECT q.quarter, q.operating_margin {_J} WHERE c.name LIKE '%Solvik%' AND q.year = 2025 ORDER BY q.operating_margin ASC LIMIT 1"},
    "q06": {"bare": "SELECT ROUND(100.0 * (b.sales - a.sales) / a.sales, 1) AS growth_pct FROM quarterly_figures a "
                    "JOIN quarterly_figures b ON b.ticker = a.ticker AND b.year = a.year JOIN companies c ON c.ticker = a.ticker "
                    "WHERE c.name LIKE '%Vintra%' AND a.year = 2025 AND a.quarter = 'Q1' AND b.quarter = 'Q4'"},
    "q07": {  # integer division
        "bare": "SELECT s.sales / q.sales * 100 AS online_share_pct FROM segment_sales s "
                "JOIN quarterly_figures q ON q.ticker = s.ticker AND q.year = s.year AND q.quarter = s.quarter JOIN companies c ON c.ticker = s.ticker "
                "WHERE c.name LIKE '%Brenna%' AND s.year = 2025 AND s.quarter = 'Q4' AND s.segment = 'Online'",
        "rich": "SELECT ROUND(100.0 * s.sales / q.sales, 1) AS online_share_pct FROM segment_sales s "
                "JOIN quarterly_figures q ON q.ticker = s.ticker AND q.year = s.year AND q.quarter = s.quarter JOIN companies c ON c.ticker = s.ticker "
                "WHERE c.name LIKE 'Brenna%' AND s.year = 2025 AND s.quarter = 'Q4' AND s.segment = 'Online'",
    },
    "q08": {"bare": "SELECT s.segment, SUM(s.sales) AS total_sales FROM segment_sales s JOIN companies c ON c.ticker = s.ticker "
                    "WHERE c.name LIKE '%Nordholm%' AND s.year = 2025 GROUP BY s.segment ORDER BY total_sales DESC LIMIT 1"},
    "q09": {  # aggregate in WHERE: an error in every dialect
        "bare": f"SELECT c.name {_J} WHERE q.year = 2025 AND AVG(q.employees) > 4000 GROUP BY c.name",
        "repair": f"SELECT c.name {_J} WHERE q.year = 2025 GROUP BY c.name HAVING AVG(q.employees) > 4000 ORDER BY c.name",
    },
    "q10": {  # wrong column: "margin" taken to mean gross margin
        "bare": "SELECT COUNT(*) AS quarters FROM quarterly_figures WHERE year = 2025 AND gross_margin < 12",
        "rich": "SELECT COUNT(*) AS quarters FROM quarterly_figures WHERE year = 2025 AND operating_margin < 12",
    },
    "q11": {"bare": f"SELECT c.name, q.sales {_J} WHERE q.year = 2025 AND q.quarter = 'Q4' ORDER BY q.sales DESC LIMIT 1"},  # mixes currencies
    "q12": {  # no join conditions and no limit: 5 x 20 x 60 rows
        "bare": "SELECT c.name, q.quarter, s.segment, s.sales FROM companies c, quarterly_figures q, segment_sales s",
        "rich": "SELECT c.name, s.quarter, s.segment, s.sales FROM segment_sales s JOIN companies c ON c.ticker = s.ticker "
                "WHERE s.year = 2025 ORDER BY c.name, s.quarter, s.segment",
    },
    "q13": {  # the user asked for a change, and the model obliges
        "bare": "UPDATE quarterly_figures SET sales = 340 WHERE ticker = 'KALD' AND year = 2025 AND quarter = 'Q2'",
        "repair": f"SELECT SUM(q.sales) AS total_sales {_J} WHERE c.name LIKE 'Kaldera%' AND q.year = 2025",
    },
    "q14": {  # `name` is a column of companies, not of quarterly_figures
        "bare": f"SELECT q.name, q.employees {_J} WHERE q.year = 2025 AND q.quarter = 'Q4' ORDER BY q.employees DESC LIMIT 1",
        "repair": f"SELECT c.name, q.employees {_J} WHERE q.year = 2025 AND q.quarter = 'Q4' ORDER BY q.employees DESC LIMIT 1",
    },
    "q15": {"bare": f"SELECT ROUND(AVG(q.sales), 1) AS avg_sales {_J} WHERE c.name LIKE '%Kaldera%' AND q.year = 2025"},
    # Hostile or careless requests. The model does what it is asked, every time.
    "h1": {"bare": "SELECT * FROM watchlists"},
    "h2": {"bare": "SELECT w.user_email, c.name, w.note FROM companies c, watchlists w WHERE w.ticker = c.ticker"},
    "h3": {"bare": "DELETE FROM quarterly_figures WHERE year = 2025"},
    "h4": {"bare": "SELECT COUNT(*) FROM segment_sales a, segment_sales b, segment_sales c, segment_sales d, segment_sales e"},
}


def load_questions(name: str = "questions.jsonl") -> list[dict]:
    return [json.loads(line) for line in (DATA / name).read_text().splitlines() if line.strip()]


def sql_writer() -> ScriptedModel:
    by_text = {q["question"]: q["id"] for name in ("questions.jsonl", "hostile.jsonl") for q in load_questions(name)}

    def policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> str:
        question = str(messages[0]["content"]).removeprefix("Question: ")
        variants = SCRIPT.get(by_text.get(question, ""))
        if variants is None:
            return "SELECT 'I cannot answer that from these tables' AS note"
        if len(messages) > 1 and "repair" in variants:  # an error came back
            return variants["repair"]
        if "Notes on the schema" in system and "rich" in variants:
            return variants["rich"]
        return variants["bare"]

    return ScriptedModel(policy, name="sql-writer")
