"""Exercise 1: the worker crashes. One job recovers on its second attempt; one never does and is dead-lettered.

Run from the code/ folder:  python -m ch13.solutions.ex1_retries
"""

import json
import shutil
from collections import Counter

from ..jobs import VAR, JobQueue
from ..run_events import load_events
from ..worker import drain, handle

attempts: Counter[str] = Counter()


def flaky(event: dict) -> dict:
    attempts[event["filing_id"]] += 1
    if event["filing_id"] == "HRB-2026Q3" and attempts["HRB-2026Q3"] == 1:
        raise TimeoutError("model API timed out")  # passes on the retry
    if event["filing_id"] == "TSS-2026Q3":
        raise RuntimeError("model API returned 500")  # never passes
    return handle(event)


def main() -> None:
    shutil.rmtree(VAR, ignore_errors=True)
    queue, events = JobQueue(), load_events()
    for event in (events[0], events[3]):
        queue.enqueue(event)
    for result in drain(queue, handler=flaky):
        print(f"job {result['job_id']}: {result['kind']}")
    for job_id in (1, 2):
        print(queue.get(job_id))
    dead = json.loads((VAR / "outbox" / "job-002.json").read_text())
    print(f"posted for the dead job: {dead['kind']}: {dead['text']}")
    shutil.rmtree(VAR, ignore_errors=True)


if __name__ == "__main__":
    main()
