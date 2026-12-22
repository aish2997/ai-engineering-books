"""What makes a run safe to stop and start again: checkpoints and an idempotent payment call.

`CheckpointStore` writes the whole state of a run to one JSON file after
every step. `Payments` stands in for a payment provider that accepts an
idempotency key: a second request with a key it has seen returns the first
result and moves no money.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ch16.approval import ApprovalRequest
from ch16.planning import Plan
from ch16.record import Event, RunRecord
from ch16.tools import Quote
from common.llm import Message, ToolCall
from worlds.helpline import HelplineWorld


class Payments:
    """The payment provider. It lives outside the agent's process, so it survives the agent crashing."""

    def __init__(self, world: HelplineWorld) -> None:
        self.world = world
        self.by_key: dict[str, dict[str, Any]] = {}

    def find(self, key: str) -> dict[str, Any] | None:
        return self.by_key.get(key)

    def pay(self, key: str, quote: Quote, reason: str, approved_by: str | None = None) -> dict[str, Any]:
        if key not in self.by_key:
            refund = self.world.issue_refund(quote.order_id, quote.amount, reason)
            self.by_key[key] = {**refund, "skus": quote.skus, "breakdown": quote.lines, "approved_by": approved_by}
        return self.by_key[key]

    def refunded_skus(self, order_id: str) -> set[str]:
        return {sku for paid in self.by_key.values() if paid["order_id"] == order_id for sku in paid["skus"]}


@dataclass
class RunState:
    """Everything needed to continue a run in a new process."""

    run_id: str
    customer: str
    status: str = "running"  # "running", "waiting_approval", "done" or "stopped"
    messages: list[Message] = field(default_factory=list)
    plan: Plan = field(default_factory=Plan)
    pending: ApprovalRequest | None = None
    record: RunRecord = field(default_factory=RunRecord)
    steps: int = 0  # tool calls made so far
    reminded: bool = False
    final: str = ""


def _encode(message: Message) -> Message:
    if "tool_calls" in message:
        return {**message, "tool_calls": [asdict(tc) for tc in message["tool_calls"]]}
    return message


def _decode(message: Message) -> Message:
    if "tool_calls" in message:
        return {**message, "tool_calls": [ToolCall(**tc) for tc in message["tool_calls"]]}
    return message


class CheckpointStore:
    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    def _path(self, run_id: str) -> Path:
        return self.folder / f"{run_id}.json"

    def exists(self, run_id: str) -> bool:
        return self._path(run_id).exists()

    def save(self, state: RunState) -> None:
        data = asdict(state)
        data["messages"] = [_encode(m) for m in state.messages]
        tmp = self._path(state.run_id).with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1))
        os.replace(tmp, self._path(state.run_id))  # atomic: a crash leaves the old file or the new one, never half

    def load(self, run_id: str) -> RunState:
        data = json.loads(self._path(run_id).read_text())
        data["messages"] = [_decode(m) for m in data["messages"]]
        data["plan"] = Plan(**data["plan"])
        data["pending"] = ApprovalRequest(**data["pending"]) if data["pending"] else None
        data["record"] = RunRecord([Event(**e) for e in data["record"]["events"]])
        return RunState(**data)
