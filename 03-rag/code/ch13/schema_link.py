"""Schema linking: pick the tables a question needs before writing the prompt.

    python -m ch13.schema_link

Kvartal's real warehouse has more tables than the three in this chapter's
database. The catalogue below describes twelve; only the first three exist in
the SQLite file. Each description is indexed like a small document and
searched with the shared BM25 index.
"""

from __future__ import annotations

import re

from ragkit import BM25Index, Chunk

from .sqlmodel import load_questions

CATALOGUE = {
    "companies": "One row per company: ticker, full name, reporting currency.",
    "quarterly_figures": "One row per company per quarter: sales, revenue, turnover, operating profit, gross margin, operating margin, "
                         "employees, headcount, capex, capital expenditure, change in sales from the previous quarter.",
    "segment_sales": "One row per company per quarter per segment: sales, revenue, turnover of each business segment.",
    "guidance": "Management's outlook: the low and high end of expected sales for the next quarter.",
    "share_prices": "Daily closing share price and traded volume per ticker.",
    "analyst_estimates": "Consensus estimates of sales and operating profit per company per quarter, by broker.",
    "report_files": "One row per published report: file name, publication date, language, page count.",
    "executives": "Chief executive, chief financial officer and board members per company, with start dates.",
    "fx_rates": "Daily exchange rates between SEK, NOK, DKK and EUR.",
    "dividends": "Dividend per share proposed and paid, per company per year.",
    "users": "Kvartal user accounts: email, firm, plan, last login.",
    "watchlists": "Which companies each user follows, with private notes.",
}


# Tables a picked table is normally joined to. In a real warehouse, read these from the foreign keys.
JOINS_TO = {
    "quarterly_figures": ["companies"],
    "segment_sales": ["companies", "quarterly_figures"],
    "guidance": ["companies"],
    "analyst_estimates": ["companies"],
}
PRIVATE = {"users", "watchlists"}  # never offered to the model, whatever the question says


def link(index: BM25Index, question: str, k: int = 3, follow_joins: bool = False) -> list[str]:
    picked = [hit.chunk.id for hit in index.search(question, k=k)]
    if follow_joins:
        for table in list(picked):
            picked += [t for t in JOINS_TO.get(table, []) if t not in picked]
    return picked


def gold_tables(sql: str) -> set[str]:
    return set(re.findall(r"(?:FROM|JOIN)\s+([a-z_]+)", sql))


def main() -> None:
    index = BM25Index([Chunk(name, name, name.replace("_", " "), "table", text) for name, text in CATALOGUE.items()])
    questions = [q for q in load_questions() if q["gold_sql"]]
    for k in (2, 3, 4):
        complete = sum(gold_tables(q["gold_sql"]) <= set(link(index, q["question"], k)) for q in questions)
        print(f"top {k} of {len(CATALOGUE)} tables: all needed tables found for {complete}/{len(questions)} questions")
    print("\nTop 3 by keyword search:")
    show(index, questions, follow_joins=False)

    public = BM25Index([c for c in index.chunks if c.id not in PRIVATE])
    print("\nTop 2 from the tables this user may read, plus the tables they join to:")
    show(public, questions, follow_joins=True)


def show(index: BM25Index, questions: list[dict], follow_joins: bool) -> None:
    complete, sizes = 0, []
    for q in questions:
        picked = link(index, q["question"], 2 if follow_joins else 3, follow_joins)
        missing = gold_tables(q["gold_sql"]) - set(picked)
        complete += not missing
        sizes.append(len(picked))
        print(f"  {q['id']}  {', '.join(picked):62s} {'missing: ' + ', '.join(sorted(missing)) if missing else ''}")
    print(f"  all needed tables found for {complete}/{len(questions)} questions; {sum(sizes) / len(sizes):.1f} tables in the prompt on average")


if __name__ == "__main__":
    main()
