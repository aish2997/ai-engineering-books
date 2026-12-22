"""Route a question to SQL, to text retrieval, or to both.

    python -m ch13.router
"""

from __future__ import annotations

import re

from common import get_model
from ragkit import BM25Index, answer, chunk_corpus, load_corpus, load_questions as load_text_questions, reader_model

from .build_db import fresh_db
from .runner import ANALYST_TABLES, Controls, ask, basic_validate
from .sqlmodel import load_questions, rich_prompt, sql_writer

# Words that signal a computation over many rows.
COMPUTE = re.compile(
    r"\b(average|averaged|total|sum|rank|highest|lowest|most|least|share|percentage|"
    r"each company|every|for each|how many company|compare|grow|grew|trend|across)\b", re.I)


def route_v1(question: str) -> str:
    return "sql" if COMPUTE.search(question) else "text"


# Version 2: a superlative about one named thing in the text ("top-selling medicine") is not a ranking.
COMPUTE_V2 = re.compile(
    r"\b(average|averaged|total (?:net )?sales|sum|rank|highest|lowest|most employees|share of|percentage|"
    r"each company|for each|every company|company-quarters|full year|full-year|grow from)\b", re.I)


def route(question: str) -> str:
    return "sql" if COMPUTE_V2.search(question) else "text"


def measure(router) -> tuple[int, int, list[str]]:
    computed = [(q["question"], "sql") for q in load_questions()]
    lookups = [(q["question"], "text") for q in load_text_questions()]
    wrong = [f"{want:4s} -> {router(q):4s} {q}" for q, want in computed + lookups if router(q) != want]
    return len(computed + lookups) - len(wrong), len(computed + lookups), wrong


CONTROLS = Controls(read_only=True, allowlist=ANALYST_TABLES, validate=basic_validate, max_rows=200, timeout_s=1.0, repairs=2)


def combined(db) -> None:
    """A question that needs both: SQL finds the company and quarter, text retrieval finds what happened."""
    question = "In which quarter of 2025 was Solvik's operating margin lowest, and what did the company write down that quarter?"
    sql_part = "In which quarter of 2025 was Solvik's operating margin lowest?"
    result = ask(get_model(sql_writer()), rich_prompt(db), db, sql_part, CONTROLS)
    quarter, margin = result.rows[0]
    doc_id = f"SOLV-2025-{quarter}"
    chunks = [c for c in chunk_corpus(load_corpus()) if c.doc_id == doc_id]  # the SQL result becomes a metadata filter
    text_question = "What did the company write down that quarter?"
    hits = BM25Index(chunks).search(text_question, k=3)
    reply = answer(get_model(reader_model()), text_question, hits)
    print("Q:", question)
    print("  SQL :", result.sql)
    print("  rows:", result.rows)
    print(f"  text: searched only {doc_id} ({len(chunks)} chunks)")
    print("  A   :", f"{quarter} 2025, at {margin} percent. {reply.text}")


def main() -> None:
    for name, router in [("v1", route_v1), ("v2", route)]:
        right, total, wrong = measure(router)
        print(f"router {name}: {right}/{total} routed correctly")
        for line in wrong:
            print("   ", line)
    print()
    combined(fresh_db())


if __name__ == "__main__":
    main()
