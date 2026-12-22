"""Three triggers, one queue: a webhook, a file landing in a folder, and a scheduled reconciliation.

Run from the code/ folder:  python -m ch13.triggers
"""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from typing import Any

from .jobs import DATA, VAR, JobQueue
from .run_events import load_events

COMPANIES = {e["filing_id"]: e["company"] for e in load_events()}


def scan_folder(folder: Path, queue: JobQueue) -> list[str]:
    """File-landing trigger: called every minute by a scheduler. Old files are dropped by deduplication."""
    out = []
    for path in sorted(folder.glob("*.txt")):
        filing_id = path.stem.removesuffix("-A")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:8]
        event = {"event_id": f"file:{path.name}:{digest}", "type": "file.landed", "filing_id": filing_id,
                 "company": COMPANIES[filing_id], "file": path.name}
        out.append(f"{path.name}: {queue.enqueue(event)[0]}")
    return out


def reconcile(upstream: list[dict[str, Any]], queue: JobQueue) -> list[str]:
    """Scheduled trigger: once a day, ask the provider what it published and queue anything we never received."""
    out = []
    for item in upstream:
        event = {**item, "event_id": f"reconcile:{item['file']}", "type": "reconcile"}
        status, _ = queue.enqueue(event)
        if status == "queued":
            out.append(f"{item['file']}: missed earlier, queued now")
    return out


def main() -> None:
    shutil.rmtree(VAR, ignore_errors=True)
    queue, events = JobQueue(), load_events()

    print("1. webhook deliveries (the provider's last three never arrive)")
    for event in events[:6]:
        print(f"   {event['event_id']} {event['file']}: {queue.enqueue(event)[0]}")

    print("2. an analyst drops two files into the shared folder")
    inbox = VAR / "inbox"
    inbox.mkdir(parents=True)
    for name in ("CTL-2026Q3.txt", "MRP-2026Q3.txt"):
        shutil.copy(DATA / "filings" / name, inbox / name)
    for line in scan_folder(inbox, queue):
        print(f"   {line}")

    print("3. the 07:00 reconciliation against the provider's list of published filings")
    upstream = list({e["file"]: {k: e[k] for k in ("filing_id", "company", "file")} for e in events}.values())
    for line in reconcile(upstream, queue) or ["nothing missed"]:
        print(f"   {line}")
    print(f"queue: {queue.counts()}")
    shutil.rmtree(VAR, ignore_errors=True)


if __name__ == "__main__":
    main()
