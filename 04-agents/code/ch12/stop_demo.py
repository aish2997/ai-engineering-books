"""An operator stops a run that is going wrong.

Run from the code/ folder:  python -m ch12.stop_demo
"""

import shutil
from datetime import datetime

from worlds.helpline import HelplineWorld

from . import store
from .agent import TASKS, helpline_model
from .gate import PER_ORDER
from .handoff import build_handoff
from .loop import start
from .store import RunState

NOW = datetime(2026, 11, 2, 15, 2)


def operator(state: RunState) -> None:
    """Stands in for a person watching the run: they press stop after the first refund goes out."""
    last = state.messages[-1]
    print(f"   step {state.steps}: {last['name']} -> {last['content'][:70]}")
    if last["name"] == "issue_refund":
        print("   operator presses stop")
        store.request_stop(state.run_id)


def main() -> None:
    shutil.rmtree(store.VAR, ignore_errors=True)
    world = HelplineWorld()
    print(f"task: {TASKS['everything']}")
    state = start(TASKS["everything"], helpline_model(), world, PER_ORDER, NOW, on_step=operator)
    print(f"status: {state.status} after {state.steps} steps\n")
    print(build_handoff(state, world))
    shutil.rmtree(store.VAR, ignore_errors=True)


if __name__ == "__main__":
    main()
