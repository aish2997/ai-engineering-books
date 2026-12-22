"""One worker process: take the ticket from the queue and run the agent on it.

    python -m ch10.worker MODE STATE_DIR

MODE is `naive` (state in memory only), `journal` (checkpoint every message)
or `keyed` (journal plus idempotency keys). The ticket is marked done only
after the run finishes, so a worker that dies leaves the ticket in the queue
for the next worker: the queue delivers each ticket at least once.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from agentkit import Step, run_agent
from worlds.helpline import SYSTEM_PROMPT

from .agent import TASK, TICKET, refund_model
from .crash import crash_point
from .durable import run_durable
from .journal import Journal
from .shop import PersistentWorld


def log(text: str) -> None:
    print(f"  [worker {os.getpid() % 1000:03d}] {text}", flush=True)


def main(mode: str, state: Path) -> None:
    queue = state / "queue.json"
    ticket = json.loads(queue.read_text())
    if ticket["done"]:
        log("queue is empty")
        return
    log(f"picked up ticket {ticket['id']}")
    world = PersistentWorld(state / "payments.json")
    model = refund_model()

    if mode == "naive":
        def on_step(step: Step) -> None:
            log(f"step {step.index}: {step.call.name} -> {step.result[:70]}")
            crash_point(f"after_tool:{step.call.name}")

        final = run_agent(model, world.tools(), ticket["task"], system=SYSTEM_PROMPT, on_step=on_step).final
    else:
        journal = Journal(state / "journal.db")
        final = run_durable(model, world.tools(), ticket["task"], journal, run_id=ticket["id"],
                            system=SYSTEM_PROMPT, keyed=(mode == "keyed"), log=log)

    log(f"reply sent: {final}")
    queue.write_text(json.dumps({**ticket, "done": True}))


def new_queue(state: Path) -> None:
    (state / "queue.json").write_text(json.dumps({"id": TICKET, "task": TASK, "done": False}))


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
