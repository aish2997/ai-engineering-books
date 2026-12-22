"""Drive the receiver with FastAPI's test client, then run the worker and deliver the results.

Needs the packages in ch13/requirements.txt. Run from the code/ folder:  python -m ch13.webhook_demo
"""

from __future__ import annotations

import json
import os
import shutil

from fastapi.testclient import TestClient

from .jobs import VAR, JobQueue
from .notify import deliver_outbox
from .run_events import load_events
from .webhook_app import app, sign
from .worker import drain

SECRET = "test-secret-for-the-demo"


def main() -> None:
    shutil.rmtree(VAR, ignore_errors=True)
    os.environ["KVARTAL_WEBHOOK_SECRET"] = SECRET
    client = TestClient(app)
    events = load_events()

    def deliver(event: dict, signature: str | None = None) -> str:
        body = json.dumps(event).encode()
        headers = {"X-Kvartal-Signature": signature or sign(body, SECRET), "Content-Type": "application/json"}
        response = client.post("/webhooks/filings", content=body, headers=headers)
        return f"{response.status_code} {response.json()}"

    print("POST /webhooks/filings")
    print(f"  new event          -> {deliver(events[0])}")
    print(f"  same event again   -> {deliver(events[0])}")
    print(f"  wrong signature    -> {deliver(events[1], signature='0' * 64)}")
    print(f"  missing field      -> {deliver({'event_id': 'evt_x', 'type': 'filing.published'})}")
    print(f"  second new event   -> {deliver(events[4])}")
    print(f"GET /jobs/1 before the worker runs -> {client.get('/jobs/1').json()}")

    drain(JobQueue())
    print(f"GET /jobs/1 after  -> {client.get('/jobs/1').json()}")
    print(f"GET /jobs/2 after  -> {client.get('/jobs/2').json()}")

    posted: list[str] = []
    print(f"\ndelivered {deliver_outbox(send=posted.append)} message(s); a second pass delivers {deliver_outbox(send=posted.append)}")
    print("the text that would be posted to Slack for job 2:\n")
    print(posted[1])
    shutil.rmtree(VAR, ignore_errors=True)


if __name__ == "__main__":
    main()
