"""Kill the refund agent right after the payment call, restart it, count the refunds.

    python -m ch10.crash_demo naive
    python -m ch10.crash_demo journal
    python -m ch10.crash_demo keyed

Each launch is a real, separate Python process. The first one is killed with
`os._exit` straight after `issue_refund` returns.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

from .shop import PersistentWorld
from .worker import new_queue

OWED = 50.15


def launch(mode: str, state: Path, crash_at: str | None) -> tuple[int, str]:
    env = dict(os.environ)
    env.pop("CRASH_AT", None)
    if crash_at:
        env["CRASH_AT"] = crash_at
    done = subprocess.run([sys.executable, "-m", "ch10.worker", mode, str(state)], env=env, capture_output=True, text=True)
    return done.returncode, done.stdout


def main(mode: str) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        state = Path(tmp)
        new_queue(state)
        attempt, code = 0, None
        while code != 0:
            attempt += 1
            print(f"launch {attempt}" + (" (will be killed after the payment call)" if attempt == 1 else " (restart)"))
            code, out = launch(mode, state, "after_tool:issue_refund" if attempt == 1 else None)
            for line in out.splitlines():
                print("  " + line.split("] ", 1)[-1].strip())  # drop the process id so the output is the same every run
            print(f"  exit code {code}")
        world = PersistentWorld(state / "payments.json")
        print("payment provider's ledger:")
        for r in world.refunds:
            print(f"  {r['refund_id']}  {r['order_id']}  ${r['amount']:.2f}")
        paid = world.paid("A-1008")
        verdict = "correct" if paid == OWED else f"WRONG: customer was owed ${OWED:.2f}"
        print(f"total refunded on A-1008: ${paid:.2f}  ({verdict})")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "naive")
