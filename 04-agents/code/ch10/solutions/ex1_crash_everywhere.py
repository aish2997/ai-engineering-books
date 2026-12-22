"""Exercise 1: kill the keyed loop at every point it can die, and check the ledger each time.

    python -m ch10.solutions.ex1_crash_everywhere
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from ..crash_demo import launch
from ..shop import PersistentWorld
from ..worker import new_queue

CRASH_POINTS = ["after_model", "after_tool:lookup_order", "after_tool:issue_refund"]


def run_with_crash(mode: str, crash_at: str) -> tuple[int, float]:
    """Returns (number of launches needed, total refunded)."""
    with tempfile.TemporaryDirectory() as tmp:
        state = Path(tmp)
        new_queue(state)
        code, _ = launch(mode, state, crash_at)
        launches = 1
        while code != 0:
            code, _ = launch(mode, state, None)
            launches += 1
        return launches, PersistentWorld(state / "payments.json").paid("A-1008")


def main() -> None:
    print(f"{'crash point':<26} {'mode':<8} launches  refunded")
    for point in CRASH_POINTS:
        for mode in ("journal", "keyed"):
            launches, paid = run_with_crash(mode, point)
            print(f"{point:<26} {mode:<8} {launches:^8}  ${paid:.2f}" + ("" if paid == 50.15 else "   <-- paid twice"))
            if mode == "keyed":
                assert paid == 50.15


if __name__ == "__main__":
    main()
