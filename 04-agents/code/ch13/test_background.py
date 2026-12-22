"""Tests for the queue, the agent and the worker. Run from the code/ folder:  python -m pytest ch13 -q"""

import json

import pytest

from . import jobs, worker
from .filing_agent import FilingJob
from .jobs import JobQueue
from .run_events import load_events
from .worker import drain, handle

EVENTS = load_events()


@pytest.fixture(autouse=True)
def fresh_var(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "VAR", tmp_path)
    return tmp_path


def queue(tmp_path) -> JobQueue:
    return JobQueue(tmp_path / "jobs.sqlite")


def test_nine_events_become_seven_jobs(tmp_path):
    q = queue(tmp_path)
    statuses = [q.enqueue(e)[0] for e in EVENTS]
    assert statuses.count("queued") == 7
    assert statuses[2] == "duplicate_event" and statuses[7] == "duplicate_content"


def test_a_job_is_claimed_once(tmp_path):
    q = queue(tmp_path)
    q.enqueue(EVENTS[0])
    assert q.claim()["job_id"] == 1 and q.claim() is None


def test_every_job_ends_with_one_outbox_message(tmp_path):
    q = queue(tmp_path)
    for e in EVENTS:
        q.enqueue(e)
    results = drain(q)
    assert [r["kind"] for r in results] == ["draft", "draft", "draft", "needs_human", "failed", "draft", "draft"]
    assert len(list((tmp_path / "outbox").glob("job-*.json"))) == 7


def test_units_are_converted_to_millions():
    message = handle(EVENTS[1])  # reported in thousands
    assert message["figures"]["revenue"]["value"] == 1284.3


def test_every_recorded_quote_is_in_the_filing():
    for event in (EVENTS[0], EVENTS[3], EVENTS[8]):
        text = " ".join(FilingJob(event).text.split())
        assert all(f["quote"] in text for f in handle(event)["figures"].values())


def test_missing_figure_is_reported_not_invented():
    message = handle(EVENTS[4])
    assert message["kind"] == "needs_human" and "operating_income" not in message["figures"]


def test_runaway_is_stopped_by_the_budget():
    message = handle(EVENTS[5])
    assert message["kind"] == "failed" and message["cost"]["tool_calls"] == worker.MAX_STEPS


def test_a_crashing_worker_retries_then_dead_letters(tmp_path):
    q = queue(tmp_path)
    q.enqueue(EVENTS[0])

    def broken(event):
        raise RuntimeError("model API unavailable")

    results = drain(q, handler=broken)
    assert len(results) == jobs.MAX_ATTEMPTS and q.get(1)["status"] == "dead"
    assert json.loads((tmp_path / "outbox" / "job-001.json").read_text())["kind"] == "failed"
