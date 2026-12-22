"""Checkpoints: save a conversation after every turn so another process can resume it."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from common import Message, ToolCall


def to_json(messages: list[Message]) -> str:
    """Messages hold ToolCall objects; turn them into plain dicts for storage."""
    plain = []
    for m in messages:
        m = dict(m)
        if "tool_calls" in m:
            m["tool_calls"] = [{"name": tc.name, "args": tc.args, "id": tc.id} for tc in m["tool_calls"]]
        plain.append(m)
    return json.dumps(plain)


def from_json(text: str) -> list[Message]:
    messages = json.loads(text)
    for m in messages:
        if "tool_calls" in m:
            m["tool_calls"] = [ToolCall(**tc) for tc in m["tool_calls"]]
    return messages


class Checkpointer:
    """One row per saved point: (thread, sequence number) -> messages and state."""

    def __init__(self, path: str | Path) -> None:
        self.db = sqlite3.connect(str(path))
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS checkpoints (thread_id TEXT, seq INTEGER, messages TEXT, state TEXT, PRIMARY KEY (thread_id, seq))"
        )

    def save(self, thread_id: str, messages: list[Message], state: dict[str, Any] | None = None) -> int:
        with self.db:
            seq = self.db.execute("SELECT COALESCE(MAX(seq), 0) + 1 FROM checkpoints WHERE thread_id = ?", (thread_id,)).fetchone()[0]
            self.db.execute("INSERT INTO checkpoints VALUES (?, ?, ?, ?)", (thread_id, seq, to_json(messages), json.dumps(state or {})))
        return seq

    def load(self, thread_id: str, seq: int | None = None) -> tuple[list[Message], dict[str, Any]]:
        """The latest checkpoint of a thread (or checkpoint `seq`). Empty if the thread is new."""
        row = self.db.execute(
            "SELECT messages, state FROM checkpoints WHERE thread_id = ? AND (seq = ? OR ? IS NULL) ORDER BY seq DESC LIMIT 1",
            (thread_id, seq, seq),
        ).fetchone()
        return (from_json(row[0]), json.loads(row[1])) if row else ([], {})

    def history(self, thread_id: str) -> list[tuple[int, int]]:
        """(seq, number of messages) for every checkpoint of a thread."""
        rows = self.db.execute("SELECT seq, messages FROM checkpoints WHERE thread_id = ? ORDER BY seq", (thread_id,))
        return [(seq, len(json.loads(messages))) for seq, messages in rows]
