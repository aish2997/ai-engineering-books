"""A journal of one agent run in SQLite: every message, in order, on disk.

One row per message. A row is committed before the loop moves on, so after
a crash the journal holds everything up to the last completed write.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from common import Message, ToolCall


def to_plain(message: Message) -> dict:
    """A message as JSON-ready data: `ToolCall` objects become dicts."""
    body = dict(message)
    if "tool_calls" in body:
        body["tool_calls"] = [{"name": tc.name, "args": tc.args, "id": tc.id} for tc in body["tool_calls"]]
    return body


def from_plain(body: dict) -> Message:
    message = dict(body)
    if "tool_calls" in message:
        message["tool_calls"] = [ToolCall(**tc) for tc in message["tool_calls"]]
    return message


class Journal:
    def __init__(self, path: Path | str) -> None:
        self.db = sqlite3.connect(path)
        self.db.execute(
            "create table if not exists journal ("
            " run_id text, seq integer, message text, primary key (run_id, seq))"
        )
        self.db.execute("create table if not exists finished (run_id text primary key, final text)")
        self.db.commit()

    def append(self, run_id: str, message: Message) -> None:
        with self.db:  # one transaction: the row is on disk when this block ends
            self.db.execute(
                "insert into journal values (?, (select coalesce(max(seq), 0) + 1 from journal where run_id = ?), ?)",
                (run_id, run_id, json.dumps(to_plain(message))),
            )

    def load(self, run_id: str) -> list[Message]:
        rows = self.db.execute("select message from journal where run_id = ? order by seq", (run_id,))
        return [from_plain(json.loads(text)) for (text,) in rows]

    def finish(self, run_id: str, final: str) -> None:
        with self.db:
            self.db.execute("insert or replace into finished values (?, ?)", (run_id, final))

    def final(self, run_id: str) -> str | None:
        row = self.db.execute("select final from finished where run_id = ?", (run_id,)).fetchone()
        return row[0] if row else None
