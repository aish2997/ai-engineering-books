"""Tests for the FastAPI receiver. Skipped when FastAPI is not installed (see ch13/requirements.txt)."""

import json

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from . import jobs  # noqa: E402
from .run_events import load_events  # noqa: E402
from .webhook_app import app, sign  # noqa: E402

SECRET = "test-secret"
EVENT = load_events()[0]


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "VAR", tmp_path)
    monkeypatch.setenv("KVARTAL_WEBHOOK_SECRET", SECRET)
    return TestClient(app)


def send(client, event, signature=None):
    body = json.dumps(event).encode()
    return client.post("/webhooks/filings", content=body, headers={"X-Kvartal-Signature": signature or sign(body, SECRET)})


def test_valid_event_is_queued_and_a_repeat_is_not(client):
    assert send(client, EVENT).json() == {"status": "queued", "job_id": 1}
    assert send(client, EVENT).json() == {"status": "duplicate_event", "job_id": None}
    assert client.get("/jobs/1").json()["status"] == "queued"


def test_bad_signature_is_rejected_and_nothing_is_queued(client):
    assert send(client, EVENT, signature="nope").status_code == 401
    assert client.get("/jobs/1").status_code == 404


def test_a_path_in_the_file_name_is_rejected(client):
    assert send(client, {**EVENT, "file": "../../worlds/helpline.py"}).status_code == 422
