"""The whole background agent, offline: events in, deduplicated jobs, a worker, results in the outbox.

Run from the code/ folder:  python -m ch13.run_events
"""

from __future__ import annotations

import json
import shutil
from typing import Any

from .jobs import DATA, VAR, JobQueue
from .worker import drain, render


def load_events() -> list[dict[str, Any]]:
    return [json.loads(line) for line in (DATA / "events.jsonl").read_text().splitlines()]


def main() -> None:
    shutil.rmtree(VAR, ignore_errors=True)
    queue = JobQueue()
    print("events received")
    for event in load_events():
        status, job_id = queue.enqueue(event)
        where = f"job {job_id}" if job_id else "-"
        print(f"  {event['event_id']}  {event['type']:<17}{event['file']:<19}{status:<18}{where}")
    print(f"\nqueue: {queue.counts()}\n")

    results = drain(queue)
    print(f"{'job':<5}{'filing':<13}{'outcome':<13}{'tool calls':>10}{'tokens':>9}")
    for r in results:
        print(f"{r['job_id']:<5}{r['filing_id']:<13}{r['kind']:<13}{r['cost']['tool_calls']:>10}{r['cost']['tokens']:>9,}")
    print(f"\nqueue: {queue.counts()}; outbox: {len(list((VAR / 'outbox').glob('*.json')))} messages\n")
    for job_id in (2, 4, 5):
        print(render(results[job_id - 1]) + "\n")
    shutil.rmtree(VAR, ignore_errors=True)


if __name__ == "__main__":
    main()
