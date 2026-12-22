"""Exercise 4: a signed timestamp, so that a captured request cannot be replayed later.

The sender signs "<timestamp>.<body>" and sends the timestamp in a header.
The receiver rejects a timestamp more than five minutes from its own clock.

Needs the packages in ch13/requirements.txt.
Run from the code/ folder:  python -m ch13.solutions.ex4_replay_protection
"""

import hashlib
import hmac
import json
from typing import Annotated

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.testclient import TestClient

from ..run_events import load_events

SECRET = "test-secret-for-the-demo"
NOW = 1_793_253_600  # the receiver's clock, fixed so that the output is repeatable
TOLERANCE_SECONDS = 300

app = FastAPI()


def sign(timestamp: str, body: bytes) -> str:
    return hmac.new(SECRET.encode(), timestamp.encode() + b"." + body, hashlib.sha256).hexdigest()


@app.post("/webhooks/filings", status_code=202)
async def receive(request: Request, x_kvartal_timestamp: Annotated[str | None, Header()] = None,
                  x_kvartal_signature: Annotated[str | None, Header()] = None):
    body = await request.body()
    if not x_kvartal_timestamp or not x_kvartal_signature or \
            not hmac.compare_digest(x_kvartal_signature, sign(x_kvartal_timestamp, body)):
        raise HTTPException(status_code=401, detail="bad signature")
    if abs(NOW - int(x_kvartal_timestamp)) > TOLERANCE_SECONDS:
        raise HTTPException(status_code=401, detail="timestamp too old")
    return {"status": "accepted"}


def main() -> None:
    client = TestClient(app)
    body = json.dumps(load_events()[0]).encode()
    for label, ts in [("sent now", NOW), ("captured and replayed an hour later", NOW - 3600)]:
        headers = {"X-Kvartal-Timestamp": str(ts), "X-Kvartal-Signature": sign(str(ts), body)}
        r = client.post("/webhooks/filings", content=body, headers=headers)
        print(f"{label}: {r.status_code} {r.json()}")
    forged = {"X-Kvartal-Timestamp": str(NOW), "X-Kvartal-Signature": sign(str(NOW - 3600), body)}
    r = client.post("/webhooks/filings", content=body, headers=forged)
    print(f"old signature with a fresh timestamp: {r.status_code} {r.json()}")


if __name__ == "__main__":
    main()
