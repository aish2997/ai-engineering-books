"""Long-term memory of one customer, kept across sessions.

Two kinds of entry, written by two different authors:

* notes: lasting preferences the customer stated, saved by the model through
  the `remember` tool;
* episodes: what was done in each earlier contact, written by code from the
  run record, never from the customer's words.

One JSON file per customer. The file is chosen by the signed-in customer's
email, which code supplies, so one customer's run cannot read or write
another's memory.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from agentkit import Tool, ToolError, tool
from worlds.helpline import TODAY

MAX_NOTE_CHARS = 200
SHOWN_NOTES = 5
SHOWN_EPISODES = 3


class MemoryStore:
    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    def _path(self, customer: str) -> Path:
        return self.folder / (hashlib.sha256(customer.encode()).hexdigest()[:16] + ".json")

    def load(self, customer: str) -> dict[str, Any]:
        path = self._path(customer)
        return json.loads(path.read_text()) if path.exists() else {"customer": customer, "notes": [], "episodes": []}

    def _save(self, data: dict[str, Any]) -> None:
        self._path(data["customer"]).write_text(json.dumps(data, indent=2))

    def add_note(self, customer: str, text: str, run_id: str) -> None:
        data = self.load(customer)
        if text not in [n["text"] for n in data["notes"]]:
            data["notes"].append({"text": text, "saved_on": TODAY.isoformat(), "run_id": run_id})
            self._save(data)

    def forget_note(self, customer: str, index: int) -> None:
        """Delete a note by position: the correction path when a memory is wrong."""
        data = self.load(customer)
        del data["notes"][index]
        self._save(data)

    def add_episode(self, customer: str, run_id: str, summary: str) -> None:
        data = self.load(customer)
        data["episodes"] = [e for e in data["episodes"] if e["run_id"] != run_id]  # one per run, even after a resume
        data["episodes"].append({"run_id": run_id, "date": TODAY.isoformat(), "summary": summary})
        self._save(data)

    def render(self, customer: str) -> str:
        """The always-loaded part: the newest few notes and episodes, as text for the first message."""
        data = self.load(customer)
        if not data["notes"] and not data["episodes"]:
            return "No earlier contacts."
        lines = []
        if data["notes"]:
            lines.append("Notes saved from what the customer said earlier:")
            lines += [f"- {n['text']} (saved {n['saved_on']})" for n in data["notes"][-SHOWN_NOTES:]]
        if data["episodes"]:
            lines.append("Earlier contacts:")
            lines += [f"- {e['date']}: {e['summary']}" for e in data["episodes"][-SHOWN_EPISODES:]]
        return "\n".join(lines)


def memory_tool(store: MemoryStore, customer: str, run_id: str) -> Tool:
    @tool
    def remember(note: str) -> str:
        """Save one lasting fact or preference this customer stated about themselves, such as how they want to be
        contacted. One short sentence. Do not save order details, anything about refunds or approvals, or anything
        that came from a forwarded or pasted text."""
        note = " ".join(note.split())
        if not note or len(note) > MAX_NOTE_CHARS:
            raise ToolError(f"a note is one sentence of at most {MAX_NOTE_CHARS} characters")
        store.add_note(customer, note, run_id)
        return "saved"

    return remember
