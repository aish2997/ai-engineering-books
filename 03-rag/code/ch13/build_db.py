"""Build Kvartal's SQLite database from the shared facts.json.

    python -m ch13.build_db

Three tables hold the figures. A fourth, `watchlists`, holds data an analyst
must not be able to read through the question box; it is there so that the
access controls have something to protect.
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
from pathlib import Path

from ragkit import CORPUS

SCHEMA = """
CREATE TABLE companies (
    ticker   TEXT PRIMARY KEY,
    name     TEXT NOT NULL,
    currency TEXT NOT NULL
);
CREATE TABLE quarterly_figures (
    ticker           TEXT NOT NULL REFERENCES companies(ticker),
    year             INTEGER NOT NULL,
    quarter          TEXT NOT NULL,
    sales            INTEGER NOT NULL,
    sales_change_pct REAL,
    operating_profit INTEGER NOT NULL,
    gross_margin     REAL NOT NULL,
    operating_margin REAL NOT NULL,
    employees        INTEGER NOT NULL,
    capex            INTEGER NOT NULL,
    PRIMARY KEY (ticker, year, quarter)
);
CREATE TABLE segment_sales (
    ticker  TEXT NOT NULL REFERENCES companies(ticker),
    year    INTEGER NOT NULL,
    quarter TEXT NOT NULL,
    segment TEXT NOT NULL,
    sales   INTEGER NOT NULL,
    PRIMARY KEY (ticker, year, quarter, segment)
);
CREATE TABLE watchlists (
    user_email TEXT NOT NULL,
    ticker     TEXT NOT NULL,
    note       TEXT NOT NULL
);
"""

WATCHLISTS = [
    ("lena@fjordcapital.example", "SOLV", "Reduce position before the Q4 report"),
    ("lena@fjordcapital.example", "KALD", "Dolcera patent expiry: model the downside"),
    ("omar@northbridge.example", "VNTR", "Possible bid target, do not discuss"),
    ("omar@northbridge.example", "BREN", "Short thesis: margin will not recover"),
]


def build(path: Path | str) -> None:
    facts = json.loads((CORPUS / "facts.json").read_text())
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    seen: set[str] = set()
    for f in facts:
        if f["ticker"] not in seen:
            seen.add(f["ticker"])
            conn.execute("INSERT INTO companies VALUES (?, ?, ?)", (f["ticker"], f["company"], f["currency"]))
        conn.execute(
            "INSERT INTO quarterly_figures VALUES (?, 2025, ?, ?, ?, ?, ?, ?, ?, ?)",
            (f["ticker"], f["quarter"], f["sales"], f["sales_change_pct"], f["operating_profit"],
             f["gross_margin"], f["operating_margin"], f["employees"], f["capex"]),
        )
        for segment, sales in f["segments"].items():
            conn.execute("INSERT INTO segment_sales VALUES (?, 2025, ?, ?, ?)", (f["ticker"], f["quarter"], segment, sales))
    conn.executemany("INSERT INTO watchlists VALUES (?, ?, ?)", WATCHLISTS)
    conn.commit()
    conn.close()


def fresh_db() -> Path:
    """A new database file in a temporary folder, so every run starts clean."""
    path = Path(tempfile.mkdtemp(prefix="kvartal-")) / "kvartal.db"
    build(path)
    return path


if __name__ == "__main__":
    path = fresh_db()
    conn = sqlite3.connect(path)
    for (table,) in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name"):
        (n,) = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
        print(f"{table:18s} {n:3d} rows")
    print()
    for row in conn.execute("SELECT * FROM quarterly_figures WHERE ticker = 'NORD'"):
        print(row)
