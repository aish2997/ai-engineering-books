"""Call the service in-process with FastAPI's test client and the scripted models."""

from __future__ import annotations

import json

import fastapi
from fastapi.testclient import TestClient

from .app import app, get_lexa
from .lexa import build

if __name__ == "__main__":
    lexa, primary, _ = build()
    app.dependency_overrides[get_lexa] = lambda: lexa
    client = TestClient(app)
    base = "/contracts/msa-harbourline"
    print(f"FastAPI {fastapi.__version__}")

    r = client.post(f"{base}/terms")
    body = r.json()
    print(f"\nPOST {base}/terms -> {r.status_code}, {body['attempts']} attempts, unverified: {body['unverified']}")
    print("  renewal_notice:", json.dumps(body["terms"]["renewal_notice"]))

    r = client.post(f"{base}/ask", json={"question": "Can the price go up?"})
    print(f"\nPOST {base}/ask -> {r.status_code}\n  {json.dumps(r.json())}")

    r = client.post(f"{base}/ask", json={"question": "What audit rights does the Customer have?"})
    print(f"\nPOST {base}/ask -> {r.status_code}\n  status={r.json()['status']} reason={r.json()['reason']} text={r.json()['text']!r}")

    r = client.post(f"{base}/ask/stream", json={"question": "How long is the initial term?"})
    print(f"\nPOST {base}/ask/stream -> {r.status_code} {r.headers['content-type']}")
    print(r.text.rstrip())

    primary.drop_stream_after = 20
    r = client.post(f"{base}/ask/stream", json={"question": "Which law governs the agreement?"})
    print("\nThe same endpoint when the connection to the model drops mid-answer:")
    print("\n".join(line for line in r.text.splitlines() if line.startswith(("event: error", "data: {\"message"))))

    print("\nPOST /contracts/nope/ask ->", client.post("/contracts/nope/ask", json={"question": "Anything?"}).status_code)
    print("POST with a two-letter question ->", client.post(f"{base}/ask", json={"question": "Hi"}).status_code)
    print("GET /usage ->", json.dumps(client.get("/usage").json()))
