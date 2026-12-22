"""Helpline's shop with a payment ledger that survives the agent's process.

`HelplineWorld` keeps its refunds in memory, which is fine until the chapter
kills the process on purpose. `PersistentWorld` stores refunds and
escalations in a JSON file, standing in for the payment provider's own
database: a separate system that remembers every payment whatever happens
to the agent.

It adds two things a real payment API has:

* an optional idempotency key on `issue_refund`: a second call with the same
  key returns the first call's response and moves no money;
* a second kind of timeout, `lost_responses`: the money moves and then the
  response is lost. `faults` (from the shared world) is the harmless kind,
  where the call fails before anything changes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agentkit import Tool, ToolError
from worlds.helpline import HelplineWorld


class Timeout(ToolError):
    """The call did not answer in time. The caller cannot tell whether it took effect."""


class PersistentWorld(HelplineWorld):
    def __init__(self, path: Path | str, faults: dict[str, int] | None = None, lost_responses: int = 0) -> None:
        super().__init__(faults)
        self.path = Path(path)
        self.lost_responses = lost_responses
        self.keys: dict[str, dict[str, Any]] = {}  # idempotency key -> the response first returned
        if self.path.exists():
            saved = json.loads(self.path.read_text())
            self.refunds, self.escalations, self.keys = saved["refunds"], saved["escalations"], saved["keys"]

    def _save(self) -> None:
        state = {"refunds": self.refunds, "escalations": self.escalations, "keys": self.keys}
        self.path.write_text(json.dumps(state, indent=2))

    def _maybe_fail(self, name: str) -> None:
        if self.faults.get(name, 0) > 0:
            self.faults[name] -= 1
            raise Timeout(f"{name} timed out before it started; nothing was changed")

    def issue_refund(self, order_id: str, amount: float, reason: str, idempotency_key: str = "") -> dict[str, Any]:
        if idempotency_key and idempotency_key in self.keys:
            # Seen this request before: answer as before, pay nothing.
            return {**self.keys[idempotency_key], "replayed": True}
        response = super().issue_refund(order_id, amount, reason)
        if idempotency_key:
            self.keys[idempotency_key] = response
        self._save()
        if self.lost_responses > 0:
            self.lost_responses -= 1
            raise Timeout("issue_refund timed out waiting for the response")
        return response

    def escalate_to_human(self, order_id: str, reason: str) -> dict[str, Any]:
        response = super().escalate_to_human(order_id, reason)
        self._save()
        return response

    def tools(self, names: list[str] | None = None) -> list[Tool]:
        """The same tools the model always sees: the key is not the model's to choose."""
        tools = super().tools(names)
        for t in tools:
            if t.name == "issue_refund":
                t.input_schema["properties"].pop("idempotency_key", None)
        return tools

    def paid(self, order_id: str) -> float:
        return round(sum(r["amount"] for r in self.refunds if r["order_id"] == order_id), 2)
