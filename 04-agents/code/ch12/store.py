"""Everything chapter 12 keeps on disk, so a run can pause in one process and resume in another.

Three things are stored under `ch12/var/`:

* `shop.json`     the shop's state (orders, refunds, escalations). It stands in for the shop's database.
* `runs/<id>.json` one file per agent run: the conversation, the tool calls not yet run, the open approval request.
* `audit.jsonl`   one line per event, append-only.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from common import Message, ToolCall
from worlds.helpline import TODAY, HelplineWorld

VAR = Path(os.environ.get("CH12_VAR", Path(__file__).parent / "var"))


def parse_time(text: str | None) -> datetime:
    """`09:14` means that time on the book's fixed "today"; a full ISO timestamp also works."""
    if not text:
        return datetime.now().replace(microsecond=0)
    if len(text) <= 5:
        return datetime.fromisoformat(f"{TODAY.isoformat()}T{text}")
    return datetime.fromisoformat(text)


# --- the shop ---------------------------------------------------------------


def load_world() -> HelplineWorld:
    world = HelplineWorld()
    path = VAR / "shop.json"
    if path.exists():
        data = json.loads(path.read_text())
        world.orders, world.refunds, world.escalations = data["orders"], data["refunds"], data["escalations"]
    return world


def save_world(world: HelplineWorld) -> None:
    VAR.mkdir(parents=True, exist_ok=True)
    data = {"orders": world.orders, "refunds": world.refunds, "escalations": world.escalations}
    (VAR / "shop.json").write_text(json.dumps(data, indent=1))


# --- one run ----------------------------------------------------------------


@dataclass
class RunState:
    """All of a run that must survive a pause. Nothing else is needed to continue it."""

    run_id: str
    task: str
    messages: list[Message] = field(default_factory=list)
    pending: list[ToolCall] = field(default_factory=list)  # calls the model asked for that have no result yet
    request: dict[str, Any] | None = None  # the approval request waiting for a person
    status: str = "running"  # running, waiting, done, stopped or handed_off
    steps: int = 0
    final: str = ""


def _encode(message: Message) -> dict[str, Any]:
    out = dict(message)
    if "tool_calls" in out:
        out["tool_calls"] = [asdict(tc) for tc in out["tool_calls"]]
    return out


def _decode(message: dict[str, Any]) -> Message:
    out = dict(message)
    if "tool_calls" in out:
        out["tool_calls"] = [ToolCall(**tc) for tc in out["tool_calls"]]
    return out


def save_run(state: RunState) -> Path:
    path = VAR / "runs" / f"{state.run_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {**asdict(state), "messages": [_encode(m) for m in state.messages]}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(path)  # a crash mid-write leaves the old file, never half a file
    return path


def load_run(run_id: str) -> RunState:
    data = json.loads((VAR / "runs" / f"{run_id}.json").read_text())
    data["messages"] = [_decode(m) for m in data["messages"]]
    data["pending"] = [ToolCall(**tc) for tc in data["pending"]]
    return RunState(**data)


def all_runs() -> list[RunState]:
    folder = VAR / "runs"
    return [load_run(p.stem) for p in sorted(folder.glob("run-*.json"))] if folder.exists() else []


def new_run_id() -> str:
    return f"run-{len(all_runs()) + 1:04d}"


# --- stop requests ----------------------------------------------------------


def request_stop(run_id: str) -> None:
    (VAR / "runs").mkdir(parents=True, exist_ok=True)
    (VAR / "runs" / f"{run_id}.stop").touch()


def stop_requested(run_id: str) -> bool:
    return (VAR / "runs" / f"{run_id}.stop").exists()


# --- the audit trail --------------------------------------------------------


def audit(now: datetime, run_id: str, actor: str, event: str, **details: Any) -> None:
    VAR.mkdir(parents=True, exist_ok=True)
    line = {"at": now.isoformat(timespec="minutes"), "run": run_id, "actor": actor, "event": event, **details}
    with (VAR / "audit.jsonl").open("a") as f:
        f.write(json.dumps(line) + "\n")


def read_audit(run_id: str | None = None) -> list[dict[str, Any]]:
    path = VAR / "audit.jsonl"
    if not path.exists():
        return []
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    return [e for e in lines if run_id is None or e["run"] == run_id]
