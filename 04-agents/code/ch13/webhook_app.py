"""The webhook receiver: verify, validate, enqueue, answer. It never runs the agent itself.

Needs the packages in ch13/requirements.txt. The chapter exercises it in-process
with FastAPI's test client:  python -m ch13.webhook_demo
"""

from __future__ import annotations

import hashlib
import hmac
import os
from typing import Annotated

from fastapi import FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, ValidationError

from .jobs import DATA, JobQueue

app = FastAPI()


class FilingEvent(BaseModel):
    event_id: str
    type: str
    filing_id: str
    company: str
    file: str
    received_at: str = ""


def sign(body: bytes, secret: str) -> str:
    """The sender computes this over the raw body; we compute it again and compare."""
    return hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


@app.post("/webhooks/filings", status_code=202)
async def receive_filing(request: Request, x_kvartal_signature: Annotated[str | None, Header()] = None):
    body = await request.body()
    secret = os.environ["KVARTAL_WEBHOOK_SECRET"]
    if not x_kvartal_signature or not hmac.compare_digest(x_kvartal_signature, sign(body, secret)):
        raise HTTPException(status_code=401, detail="bad signature")
    try:
        event = FilingEvent.model_validate_json(body)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors(include_url=False, include_input=False))
    if not (DATA / "filings" / event.file).is_file() or "/" in event.file:
        raise HTTPException(status_code=422, detail=f"unknown filing file {event.file!r}")
    status, job_id = JobQueue().enqueue(event.model_dump())
    return {"status": status, "job_id": job_id}


@app.get("/jobs/{job_id}")
async def job_status(job_id: int):
    job = JobQueue().get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="no such job")
    return job
