"""Three scripted models standing in for a large, a medium and a small tier.

Every figure in this file (prices, latencies, which tickets each tier gets
wrong) is the book's illustration. None of it measures a real model.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from common import Message, Model, Reply, ScriptedModel, ToolSpec, get_model

DATA = Path(__file__).parent / "data"

INTENTS = [
    "order_status",
    "return_refund",
    "shipping",
    "warranty",
    "order_change",
    "payment",
    "account",
    "other",
]

SYSTEM = f"""You label customer messages for Helpline, the support desk of an online electronics shop.

Choose the one intent that says what the customer needs us to do next:
- order_status: where an order is, or why it has not arrived
- return_refund: sending an item back, or getting money back for an item
- shipping: delivery options, prices, destinations, damage in transit
- warranty: a product that is faulty or broken, and what is covered
- order_change: cancelling or changing an order that has not shipped
- payment: charges, cards, invoices, tax
- account: login, password, account details
- other: anything else

Reply with JSON only: {{"intent": "<one of {", ".join(INTENTS)}>", "confidence": <0.0 to 1.0>}}"""


@dataclass(frozen=True)
class Ticket:
    id: str
    text: str
    intent: str
    hard: bool


def load_tickets() -> list[Ticket]:
    lines = (DATA / "tickets.jsonl").read_text(encoding="utf-8").splitlines()
    return [Ticket(**json.loads(line)) for line in lines if line.strip()]


# --- the script: what each stand-in model says ------------------------------
# Only the exceptions are listed. Everywhere else a tier gives the correct
# intent with high confidence.

SMALL_SCRIPT: dict[str, tuple[str, float]] = {
    "T05": ("order_status", 0.71),   # right, but unsure
    "T17": ("warranty", 0.76),       # right, but unsure
    "T29": ("warranty", 0.62),
    "T30": ("order_change", 0.91),   # wrong and sure of itself
    "T31": ("warranty", 0.64),
    "T32": ("return_refund", 0.58),
    "T33": ("payment", 0.66),
    "T34": ("shipping", 0.55),
    "T35": ("account", 0.74),
    "T36": ("other", 0.48),
    "T37": ("warranty", 0.88),       # hard, and right
    "T38": ("account", 0.93),        # wrong and sure of itself
    "T39": ("shipping", 0.72),       # hard, right, unsure
    "T40": ("billing", 0.83),        # a label that is not in the list
}
MEDIUM_SCRIPT: dict[str, tuple[str, float]] = {
    "T30": ("order_change", 0.80),
    "T31": ("warranty", 0.78),
    "T32": ("return_refund", 0.70),
    "T36": ("other", 0.60),
    "T38": ("account", 0.85),
}
MEDIUM_HIGH_EFFORT_SCRIPT: dict[str, tuple[str, float]] = {
    "T31": ("warranty", 0.80),
    "T38": ("account", 0.75),
}
LARGE_SCRIPT: dict[str, tuple[str, float]] = {
    "T31": ("warranty", 0.82),
}


def _policy(script: dict[str, tuple[str, float]], thinking_tokens: int):
    by_text = {t.text: t for t in load_tickets()}

    def policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> Reply:
        ticket = by_text[str(messages[-1]["content"])]
        default_confidence = 0.90 + (int(ticket.id[1:]) % 9) / 100
        intent, confidence = script.get(ticket.id, (ticket.intent, default_confidence))
        text = json.dumps({"intent": intent, "confidence": confidence})
        # Reasoning tokens are billed as output tokens, so they are added here.
        return Reply(text=text, output_tokens=len(text) // 4 + thinking_tokens)

    return policy


# --- a tier: a model plus what it costs and how long it takes ---------------


@dataclass(frozen=True)
class Tier:
    name: str
    model: Model
    usd_per_mtok_in: float    # dollars per million input tokens
    usd_per_mtok_out: float   # dollars per million output tokens
    base_latency_s: float     # time before the first output token
    s_per_output_token: float

    def cost(self, reply: Reply) -> float:
        return (reply.input_tokens * self.usd_per_mtok_in + reply.output_tokens * self.usd_per_mtok_out) / 1_000_000

    def latency(self, reply: Reply) -> float:
        """Simulated, not slept: a fixed wait plus time for each output token."""
        return self.base_latency_s + reply.input_tokens * 0.0002 + reply.output_tokens * self.s_per_output_token


def _tier(name: str, script: dict, thinking: int, live_id: str, price_in: float, price_out: float, base: float, per_token: float) -> Tier:
    model = get_model(ScriptedModel(_policy(script, thinking), name=name), live_model=live_id)
    return Tier(name, model, price_in, price_out, base, per_token)


def large() -> Tier:
    return _tier("large", LARGE_SCRIPT, 150, "claude-opus-5-5", 10.00, 40.00, 0.90, 0.012)


def medium(effort: str = "low") -> Tier:
    if effort == "high":
        return _tier("medium (high effort)", MEDIUM_HIGH_EFFORT_SCRIPT, 300, "claude-sonnet-5-5", 2.00, 8.00, 0.50, 0.006)
    return _tier("medium", MEDIUM_SCRIPT, 40, "claude-sonnet-5-5", 2.00, 8.00, 0.50, 0.006)


def small() -> Tier:
    return _tier("small", SMALL_SCRIPT, 0, "claude-haiku-5-5", 0.20, 0.80, 0.25, 0.004)


# --- one classification, with its bookkeeping --------------------------------


@dataclass
class Result:
    ticket_id: str
    intent: str | None        # None when the reply could not be used
    confidence: float
    cost: float
    latency: float
    path: str                 # which tier(s) handled it, e.g. "small" or "small>large"


def parse(text: str) -> tuple[str | None, float]:
    """Read the model's JSON. An intent outside the list counts as no answer."""
    try:
        data = json.loads(text)
        intent, confidence = data["intent"], float(data["confidence"])
    except (ValueError, KeyError, TypeError):
        return None, 0.0
    return (intent if intent in INTENTS else None), confidence


def classify(tier: Tier, ticket: Ticket) -> Result:
    reply = tier.model.complete(ticket.text, system=SYSTEM, max_tokens=1024)
    intent, confidence = parse(reply.text)
    return Result(ticket.id, intent, confidence, tier.cost(reply), tier.latency(reply), tier.name)
