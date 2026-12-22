"""Deliver outbox messages to Slack through an incoming webhook.

Written from Slack's documentation and NOT executed for this book (there is
no workspace to post to). Set SLACK_WEBHOOK_URL to the URL Slack gives you
when you add an incoming webhook to a channel. The URL is a secret.
"""

from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path
from typing import Any, Callable

from . import jobs
from .worker import render


def post_to_slack(text: str) -> None:
    """POST {"text": ...} as JSON to the webhook URL. Slack answers HTTP 200 with the body `ok`."""
    request = urllib.request.Request(
        os.environ["SLACK_WEBHOOK_URL"],
        data=json.dumps({"text": text}).encode(),
        headers={"Content-type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=10) as response:  # raises HTTPError on 4xx/5xx
        if response.read().decode() != "ok":
            raise RuntimeError("Slack did not accept the message")


def deliver_outbox(send: Callable[[str], None] = post_to_slack) -> int:
    """Send every outbox message not yet sent; mark each one so a re-run does not post it twice."""
    sent = 0
    for path in sorted((jobs.VAR / "outbox").glob("job-*.json")):
        marker: Path = path.with_suffix(".sent")
        if marker.exists():
            continue
        message: dict[str, Any] = json.loads(path.read_text())
        send(render(message))
        marker.touch()
        sent += 1
    return sent
