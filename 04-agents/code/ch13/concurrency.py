"""A concurrency limit: many jobs queued, at most three in flight, each run exactly once.

Run from the code/ folder:  python -m ch13.concurrency
"""

from __future__ import annotations

import shutil
import threading
import time
from collections import Counter
from typing import Any

from .jobs import VAR, JobQueue
from .run_events import load_events
from .worker import drain

in_flight = 0
peak = 0
runs: Counter[str] = Counter()
lock = threading.Lock()


def slow_handler(event: dict[str, Any]) -> dict[str, Any]:
    """Stands in for an agent run that takes a while (model calls are slow)."""
    global in_flight, peak
    with lock:
        in_flight += 1
        peak = max(peak, in_flight)
        runs[event["event_id"]] += 1
    time.sleep(0.05)
    with lock:
        in_flight -= 1
    return {"kind": "draft", "channel": "#test", "filing_id": event["filing_id"], "company": event["company"],
            "file": event["file"], "text": "", "figures": {}, "cost": {"tool_calls": 0, "model_calls": 0, "tokens": 0}}


def main() -> None:
    global peak
    template = load_events()[0]
    for workers in (1, 3):
        shutil.rmtree(VAR, ignore_errors=True)
        queue = JobQueue()
        runs.clear()
        peak = 0
        for i in range(12):  # twelve distinct filing ids, so twelve distinct jobs
            queue_event = {**template, "event_id": f"evt_{i:03d}", "filing_id": f"F-{i:03d}"}
            queue.enqueue(queue_event)
        started = time.perf_counter()
        results = drain(queue, workers=workers, handler=slow_handler)
        elapsed = time.perf_counter() - started
        print(f"workers={workers}: {len(results)} jobs done, peak in flight {peak}, "
              f"each run once: {set(runs.values()) == {1}}, about {round(elapsed, 1)}s")
    shutil.rmtree(VAR, ignore_errors=True)


if __name__ == "__main__":
    main()
