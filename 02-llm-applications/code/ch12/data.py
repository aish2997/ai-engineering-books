"""Load the ticket dataset and split it the same way every time."""

from __future__ import annotations

import json
from pathlib import Path

DATA = Path(__file__).parent / "data" / "tickets.jsonl"

CATEGORIES = [
    "order_status",
    "shipping_info",
    "return_request",
    "refund_status",
    "warranty_claim",
    "cancel_or_change",
    "payment_billing",
    "product_question",
]


def load_tickets() -> list[dict]:
    return [json.loads(line) for line in DATA.open()]


def split(tickets: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    """Train (600), validation (200), test (200). The file is already shuffled."""
    return tickets[:600], tickets[600:800], tickets[800:]


def texts(tickets: list[dict]) -> list[str]:
    return [t["text"] for t in tickets]


def labels(tickets: list[dict]) -> list[str]:
    return [t["label"] for t in tickets]
