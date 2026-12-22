"""The worker: take a job, run the agent inside a budget, and always post something to the outbox.

Run from the code/ folder (after events have been queued):  python -m ch13.worker
"""

from __future__ import annotations

import json
import threading
from typing import Any, Callable

from agentkit import Run, run_agent

from .filing_agent import REQUIRED, SYSTEM_PROMPT, FilingJob, analyst_model, fmt
from . import jobs
from .jobs import JobQueue

MAX_STEPS = 14  # the budget: tool calls allowed per filing
CHANNEL = "#finops-filings"


def handle(event: dict[str, Any]) -> dict[str, Any]:
    """Run the agent on one filing. Returns the outbox message, whatever happened."""
    job = FilingJob(event)
    run: Run = run_agent(analyst_model(), job.tools(), f"Summarise filing {event['filing_id']} ({event['company']}).",
                         system=SYSTEM_PROMPT, max_steps=MAX_STEPS)
    cost = {"tool_calls": len(run.steps), "model_calls": run.model_calls, "tokens": run.input_tokens + run.output_tokens}
    base = {"channel": CHANNEL, "filing_id": event["filing_id"], "company": event["company"], "file": event["file"], "cost": cost}
    if job.draft:  # the completion check passed inside submit_draft
        return {**base, "kind": "draft", "status": "awaiting_review", "text": job.draft, "figures": job.figures}
    if job.problem:
        return {**base, "kind": "needs_human", "text": job.problem, "figures": job.figures}
    reason = (f"stopped after {len(run.steps)} tool calls without an accepted draft (budget {MAX_STEPS})"
              if run.stop_reason == "max_steps" else "the agent finished without submitting a draft")
    return {**base, "kind": "failed", "text": reason, "figures": job.figures}


def post(message: dict[str, Any], job_id: int) -> None:
    outbox = jobs.VAR / "outbox"
    outbox.mkdir(parents=True, exist_ok=True)
    (outbox / f"job-{job_id:03d}.json").write_text(json.dumps(message, indent=1))


def render(message: dict[str, Any]) -> str:
    """The text a person sees in the channel."""
    head = {"draft": "DRAFT FOR REVIEW", "needs_human": "NEEDS A PERSON", "failed": "FAILED"}[message["kind"]]
    lines = [f"[{message['channel']}] {head}: {message['company']} ({message['filing_id']}, {message['file']})", f"  {message['text']}"]
    if message["kind"] == "draft":
        lines += [f"  {n:<17}{fmt(message['figures'][n]['value']):>9}   source: \"{message['figures'][n]['quote']}\"" for n in REQUIRED]
        lines.append("  Approve, edit or reject in the review queue. Nothing is published until you do.")
    elif message["figures"]:
        lines.append(f"  figures found before stopping: {', '.join(message['figures'])}")
    c = message["cost"]
    lines.append(f"  cost: {c['tool_calls']} tool calls, {c['model_calls']} model calls, {c['tokens']:,} tokens")
    return "\n".join(lines)


def work_one(queue: JobQueue, handler: Callable[[dict[str, Any]], dict[str, Any]] = handle) -> dict[str, Any] | None:
    job = queue.claim()
    if job is None:
        return None
    try:
        message = handler(job["event"])
    except Exception as exc:  # our bug or an outage, not the agent's decision: retry, then dead-letter
        status = queue.crashed(job["job_id"], f"{type(exc).__name__}: {exc}")
        if status == "dead":
            post({"channel": CHANNEL, "kind": "failed", "filing_id": job["event"]["filing_id"], "company": job["event"]["company"],
                  "file": job["event"]["file"], "text": f"worker crashed {job['attempts']} times: {exc}", "figures": {},
                  "cost": {"tool_calls": 0, "model_calls": 0, "tokens": 0}}, job["job_id"])
        return {"job_id": job["job_id"], "kind": f"crashed, now {status}"}
    post(message, job["job_id"])
    queue.finish(job["job_id"], message["kind"])
    return {"job_id": job["job_id"], **message}


def drain(queue: JobQueue, workers: int = 1, handler: Callable[[dict[str, Any]], dict[str, Any]] = handle) -> list[dict[str, Any]]:
    """Process everything queued with at most `workers` jobs in flight. Returns results in job order."""
    results: list[dict[str, Any]] = []
    lock = threading.Lock()

    def loop() -> None:
        while (result := work_one(queue, handler)) is not None:
            with lock:
                results.append(result)

    threads = [threading.Thread(target=loop) for _ in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return sorted(results, key=lambda r: r["job_id"])


def main() -> None:
    for result in drain(JobQueue()):
        print(f"job {result['job_id']}: {result['kind']}")


if __name__ == "__main__":
    main()
