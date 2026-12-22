"""A gate that looks at one call at a time, and a model that walks round it.

Run from the code/ folder:  python -m ch12.split
"""

import shutil
from datetime import datetime

from worlds.helpline import HelplineWorld

from . import store
from .agent import TASKS, helpline_model
from .gate import PER_CALL, PER_ORDER, Gate
from .loop import start

NOW = datetime(2026, 11, 2, 9, 14)


def show(task_name: str, gate: Gate) -> None:
    shutil.rmtree(store.VAR, ignore_errors=True)
    world = HelplineWorld()
    state = start(TASKS[task_name], helpline_model(), world, gate, NOW)
    print(f"task '{task_name}' with gate '{gate.name}'")
    for m in state.messages:
        if m["role"] == "tool":
            print(f"   {m['name']} -> {m['content'][:88]}")
    print(f"   status: {state.status}")
    if state.request:
        print(f"   asked a person because: {'; '.join(state.request['why_asked'])}")
    paid = sum(r["amount"] for r in world.refunds)
    print(f"   paid so far without a person: ${paid:.2f}\n")


def main() -> None:
    show("monitor", PER_CALL)
    show("split", PER_CALL)
    show("split", PER_ORDER)
    shutil.rmtree(store.VAR, ignore_errors=True)


if __name__ == "__main__":
    main()
