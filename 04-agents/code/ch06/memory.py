"""Long-term memory for an agent, with the standard library only.

`NotesFile` is the simplest thing that works: one text file per user.
`MemoryStore` is what you move to when you need to update, delete and
retrieve single memories: one SQLite table, every row owned by one user.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path


class NotesFile:
    """One plain-text notes file per user. Read whole, appended to, never edited."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)

    def _path(self, user_id: str) -> Path:
        # Never build a path from user input directly: hash the id.
        return self.folder / (hashlib.sha256(user_id.encode()).hexdigest()[:16] + ".md")

    def read(self, user_id: str) -> str:
        path = self._path(user_id)
        return path.read_text() if path.exists() else ""

    def append(self, user_id: str, note: str, when: str) -> None:
        with self._path(user_id).open("a") as f:
            f.write(f"- {when}: {note}\n")


@dataclass
class Memory:
    id: int
    user_id: str
    kind: str  # "preference", "fact" (semantic memory) or "episode" (episodic memory)
    key: str  # for preferences and facts: what the memory is about, one live value per key
    text: str
    source: str  # the session that produced it
    created_on: str

    def line(self) -> str:
        return f"[#{self.id} {self.kind}, {self.created_on}, session {self.source}] {self.text}"


_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('preference', 'fact', 'episode')),
    key TEXT NOT NULL DEFAULT '',
    text TEXT NOT NULL,
    source TEXT NOT NULL,
    created_on TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1
);
CREATE INDEX IF NOT EXISTS memories_user ON memories (user_id, active, kind);
"""

_STOPWORDS = {"the", "a", "an", "my", "of", "for", "to", "and", "has", "did", "is", "it", "i", "on", "in", "from", "about", "what", "with"}


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9$.-]+", text.lower())) - _STOPWORDS


class MemoryStore:
    """Memories in SQLite. Every method takes the user id; no query crosses users."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        self.db = sqlite3.connect(str(path))
        self.db.executescript(_SCHEMA)

    def remember(self, user_id: str, kind: str, text: str, source: str, when: str, key: str = "") -> int:
        """Save one memory. A preference or fact replaces the live memory with the same key."""
        with self.db:
            if kind != "episode":
                if not key:
                    raise ValueError("a preference or fact needs a key")
                self.db.execute("UPDATE memories SET active = 0 WHERE user_id = ? AND key = ? AND active = 1", (user_id, key))
            cur = self.db.execute(
                "INSERT INTO memories (user_id, kind, key, text, source, created_on) VALUES (?, ?, ?, ?, ?, ?)",
                (user_id, kind, key, text, source, when),
            )
        return int(cur.lastrowid)

    def _rows(self, where: str, args: tuple) -> list[Memory]:
        sql = f"SELECT id, user_id, kind, key, text, source, created_on FROM memories WHERE {where} ORDER BY id"
        return [Memory(*row) for row in self.db.execute(sql, args)]

    def profile(self, user_id: str) -> list[Memory]:
        """The user's live preferences and facts: small enough to load on every turn."""
        return self._rows("user_id = ? AND active = 1 AND kind != 'episode'", (user_id,))

    def search_episodes(self, user_id: str, query: str, limit: int = 3) -> list[Memory]:
        """Past episodes ranked by how many of the query's words they contain."""
        wanted = _words(query)
        scored = [(len(wanted & _words(m.text)), m) for m in self._rows("user_id = ? AND active = 1 AND kind = 'episode'", (user_id,))]
        scored = [(s, m) for s, m in scored if s > 0]
        return [m for s, m in sorted(scored, key=lambda sm: (-sm[0], -sm[1].id))[:limit]]

    def retire(self, user_id: str, memory_id: int) -> bool:
        """Stop using one memory. The row stays, marked inactive, as a record of what was believed."""
        with self.db:
            cur = self.db.execute("UPDATE memories SET active = 0 WHERE user_id = ? AND id = ? AND active = 1", (user_id, memory_id))
        return cur.rowcount == 1

    def erase_user(self, user_id: str) -> int:
        """Delete every row for one user, live or not. For a deletion request."""
        with self.db:
            cur = self.db.execute("DELETE FROM memories WHERE user_id = ?", (user_id,))
        return cur.rowcount

    def count(self, user_id: str, include_inactive: bool = False) -> int:
        where = "user_id = ?" + ("" if include_inactive else " AND active = 1")
        return self.db.execute(f"SELECT COUNT(*) FROM memories WHERE {where}", (user_id,)).fetchone()[0]
