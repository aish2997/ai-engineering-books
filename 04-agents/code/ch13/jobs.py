"""A small durable job queue on SQLite (standard library only).

Three ideas:

* `enqueue` is where deduplication happens: an event id seen before is
  dropped, and so is a filing whose content is already queued or done.
* `claim` hands one queued job to one worker, atomically, so two workers
  never run the same job.
* a job that crashes goes back to the queue up to `MAX_ATTEMPTS` times, then
  is marked dead for a person to look at.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent
DATA = HERE / "data"
VAR = Path(os.environ.get("CH13_VAR", HERE / "var"))
MAX_ATTEMPTS = 3

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (event_id TEXT PRIMARY KEY, received_at TEXT);
CREATE TABLE IF NOT EXISTS jobs (
    job_id INTEGER PRIMARY KEY AUTOINCREMENT,
    dedupe_key TEXT UNIQUE,          -- filing id + hash of the filing's content
    event TEXT, status TEXT DEFAULT 'queued', attempts INTEGER DEFAULT 0, outcome TEXT DEFAULT ''
);
"""


def content_key(event: dict[str, Any]) -> str:
    """Same filing, same bytes -> same key, whatever the event was called."""
    digest = hashlib.sha256((DATA / "filings" / event["file"]).read_bytes()).hexdigest()[:12]
    return f"{event['filing_id']}:{digest}"


def _var() -> Path:
    return VAR  # looked up at call time, so tests can point VAR at a temporary folder


class JobQueue:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or _var() / "jobs.sqlite"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None)  # one connection per call: safe across threads
        db.row_factory = sqlite3.Row
        return db

    def enqueue(self, event: dict[str, Any]) -> tuple[str, int | None]:
        """Returns ("queued", job_id), ("duplicate_event", None) or ("duplicate_content", job_id)."""
        db = self._connect()
        try:
            db.execute("BEGIN IMMEDIATE")
            try:
                db.execute("INSERT INTO events VALUES (?, ?)", (event["event_id"], event.get("received_at", "")))
            except sqlite3.IntegrityError:
                db.execute("ROLLBACK")
                return "duplicate_event", None
            key = content_key(event)
            existing = db.execute("SELECT job_id FROM jobs WHERE dedupe_key = ?", (key,)).fetchone()
            if existing:
                db.execute("COMMIT")
                return "duplicate_content", existing["job_id"]
            cur = db.execute("INSERT INTO jobs (dedupe_key, event) VALUES (?, ?)", (key, json.dumps(event)))
            db.execute("COMMIT")
            return "queued", cur.lastrowid
        finally:
            db.close()

    def claim(self) -> dict[str, Any] | None:
        """Take the oldest queued job, or None. The write lock makes the read-then-update atomic."""
        db = self._connect()
        try:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM jobs WHERE status = 'queued' ORDER BY job_id LIMIT 1").fetchone()
            if row:
                db.execute("UPDATE jobs SET status = 'running', attempts = attempts + 1 WHERE job_id = ?", (row["job_id"],))
            db.execute("COMMIT")
            return {"job_id": row["job_id"], "attempts": row["attempts"] + 1, "event": json.loads(row["event"])} if row else None
        finally:
            db.close()

    def finish(self, job_id: int, outcome: str) -> None:
        with self._connect() as db:
            db.execute("UPDATE jobs SET status = 'done', outcome = ? WHERE job_id = ?", (outcome, job_id))

    def crashed(self, job_id: int, error: str) -> str:
        """The worker itself failed (not the agent). Retry a few times, then give up loudly."""
        with self._connect() as db:
            attempts = db.execute("SELECT attempts FROM jobs WHERE job_id = ?", (job_id,)).fetchone()["attempts"]
            status = "queued" if attempts < MAX_ATTEMPTS else "dead"
            db.execute("UPDATE jobs SET status = ?, outcome = ? WHERE job_id = ?", (status, error, job_id))
        return status

    def get(self, job_id: int) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute("SELECT job_id, status, attempts, outcome FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return dict(row) if row else None

    def counts(self) -> dict[str, int]:
        with self._connect() as db:
            return {r["status"]: r["n"] for r in db.execute("SELECT status, COUNT(*) n FROM jobs GROUP BY status")}
