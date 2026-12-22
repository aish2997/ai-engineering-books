"""Keep conversations in your own database and resume them later.

Run from the code/ folder:  python -m ch07.store
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
from pathlib import Path

from common import Message, ToolCall

from ch07.chat import load_chat, run_chat
from ch07.strategies import FoldingWindow, memory_note_window

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    note TEXT NOT NULL DEFAULT '',        -- the memory note so far
    folded_turns INTEGER NOT NULL DEFAULT 0  -- how many turns the note already covers
);
CREATE TABLE IF NOT EXISTS messages (
    conversation_id TEXT NOT NULL REFERENCES conversations(id),
    seq INTEGER NOT NULL,                 -- position in the conversation
    body TEXT NOT NULL,                   -- the message as JSON
    PRIMARY KEY (conversation_id, seq)
);
"""


def to_json(message: Message) -> str:
    body = dict(message)
    if "tool_calls" in body:
        body["tool_calls"] = [{"name": tc.name, "args": tc.args, "id": tc.id} for tc in body["tool_calls"]]
    return json.dumps(body)


def from_json(text: str) -> Message:
    body = json.loads(text)
    if "tool_calls" in body:
        body["tool_calls"] = [ToolCall(**tc) for tc in body["tool_calls"]]
    return body


class ConversationStore:
    def __init__(self, path: Path) -> None:
        self.db = sqlite3.connect(path)
        self.db.executescript(SCHEMA)

    def save(self, conversation_id: str, history: list[Message], strategy: FoldingWindow) -> None:
        """Append the messages not stored yet and update the note. One transaction."""
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO conversations (id) VALUES (?)", (conversation_id,))
            (stored,) = self.db.execute(
                "SELECT COUNT(*) FROM messages WHERE conversation_id = ?", (conversation_id,)).fetchone()
            self.db.executemany(
                "INSERT INTO messages (conversation_id, seq, body) VALUES (?, ?, ?)",
                [(conversation_id, seq, to_json(m)) for seq, m in enumerate(history[stored:], start=stored)])
            self.db.execute("UPDATE conversations SET note = ?, folded_turns = ? WHERE id = ?",
                            (strategy.text, strategy.folded, conversation_id))

    def load(self, conversation_id: str, strategy: FoldingWindow) -> list[Message]:
        """Return the stored history and put the saved note back into `strategy`."""
        note, folded = self.db.execute(
            "SELECT note, folded_turns FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
        strategy.text, strategy.folded = note, folded
        rows = self.db.execute(
            "SELECT body FROM messages WHERE conversation_id = ? ORDER BY seq", (conversation_id,))
        return [from_json(body) for (body,) in rows]


def main() -> None:
    turns = load_chat()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "helpline.db"

        # Monday: the customer chats for 30 turns, then closes the tab.
        strategy = memory_note_window()
        first = run_chat(strategy, turns[:30])
        store = ConversationStore(path)
        store.save("conv-881", first.history, strategy)
        store.db.close()
        print(f"saved {len(first.history)} messages; note covers {strategy.folded} turns")

        # Tuesday: a different process picks the conversation up.
        strategy = memory_note_window()
        store = ConversationStore(path)
        history = store.load("conv-881", strategy)
        print(f"loaded {len(history)} messages; note covers {strategy.folded} turns")
        second = run_chat(strategy, turns[30:], history=history)
        store.save("conv-881", second.history, strategy)
        (count,) = store.db.execute("SELECT COUNT(*) FROM messages").fetchone()
        store.db.close()

        for turn in (45, 58, 60):
            log = next(l for l in second.logs if l.turn == turn)
            print(f"turn {turn}: {log.reply}  [{'pass' if log.passed else 'FAIL'}]")
        print(f"stored messages after resume: {count}")
        print(f"first request after resume: {second.logs[0].input_tokens:,} input tokens")


if __name__ == "__main__":
    main()
