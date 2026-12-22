"""The same search with SQLite's built-in full-text engine, FTS5.

Run from the code/ folder:  python -m ch02.fts5_demo

Needs no install: FTS5 is compiled into the sqlite3 module of most Python builds.
"""

from __future__ import annotations

import sqlite3
from typing import Any

from ragkit import Chunk, Hit, chunk_corpus, load_corpus, load_questions, mrr, recall_at_k, terms

KINDS = ["event", "figure", "paraphrase", "all"]


def build(chunks: list[Chunk], tokenizer: str) -> sqlite3.Connection:
    db = sqlite3.connect(":memory:")
    db.execute(f"CREATE VIRTUAL TABLE chunks USING fts5(id UNINDEXED, title, section, body, tokenize = '{tokenizer}')")
    db.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?)", [(c.id, c.title, c.section, c.text) for c in chunks])
    return db


def or_query(question: str) -> str:
    """FTS5 joins bare words with AND. Quote each term and join with OR instead."""
    return " OR ".join(f'"{t}"' for t in terms(question))


def search(db: sqlite3.Connection, by_id: dict[str, Chunk], match: str, k: int = 5, title_weight: float = 1.0) -> list[Hit]:
    # bm25() takes one weight per column, in table order. Lower is better, so sort ascending.
    rows = db.execute(
        "SELECT id, bm25(chunks, 0.0, ?, 1.0, 1.0) AS score FROM chunks WHERE chunks MATCH ? ORDER BY score LIMIT ?",
        (title_weight, match, k),
    ).fetchall()
    return [Hit(by_id[chunk_id], -score) for chunk_id, score in rows]


def evaluate(db: sqlite3.Connection, by_id: dict[str, Chunk], questions: list[dict[str, Any]], **options: float) -> str:
    cells = []
    for kind in KINDS:
        qs = [q for q in questions if kind in (q["kind"], "all")]
        results = [search(db, by_id, or_query(q["question"]), **options) for q in qs]
        recall = sum(recall_at_k(h, q) for h, q in zip(results, qs)) / len(qs)
        rank = sum(mrr(h, q) for h, q in zip(results, qs)) / len(qs)
        cells.append(f"{recall:.2f} / {rank:.2f}")
    return "".join(f"{c:>14s}" for c in cells)


def main() -> None:
    print("SQLite", sqlite3.sqlite_version)
    chunks = chunk_corpus(load_corpus())
    by_id = {c.id: c for c in chunks}
    questions = [q for q in load_questions() if q["doc_id"]]
    plain, porter = build(chunks, "unicode61"), build(chunks, "porter unicode61")

    question = "What did the walkout by Brenna's warehouse staff cost in lost sales?"
    print(f"\nQ: {question}")
    as_and = " ".join(f'"{t}"' for t in terms(question))
    print(f"terms joined with AND: {len(search(plain, by_id, as_and))} results")
    print(f"terms joined with OR : {or_query(question)}")
    for rank, hit in enumerate(search(plain, by_id, or_query(question)), start=1):
        print(f"  {rank}. {hit.score:5.2f}  {hit.chunk.id}")

    print("\nchunks matched by one word:  unicode61  porter")
    for word in ["employee", "delivery", "acquire"]:
        counts = [db.execute("SELECT count(*) FROM chunks WHERE chunks MATCH ?", (word,)).fetchone()[0] for db in (plain, porter)]
        print(f"  {word:24s} {counts[0]:10d} {counts[1]:7d}")

    print(f"\nrecall@5 / MRR      {''.join(f'{k:>14s}' for k in KINDS)}")
    print(f"unicode61           {evaluate(plain, by_id, questions)}")
    print(f"porter stemming     {evaluate(porter, by_id, questions)}")
    print(f"porter, title x 3   {evaluate(porter, by_id, questions, title_weight=3.0)}")


if __name__ == "__main__":
    main()
