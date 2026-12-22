"""Exercise 2: a timeout handled by the model, then by a retry wrapper in code.

    python -m ch10.solutions.ex2_retry_in_code
"""

from __future__ import annotations

import random
import tempfile
from pathlib import Path

from agentkit import run_agent
from worlds.helpline import SYSTEM_PROMPT

from ..agent import TASK, refund_model
from ..retry import RetryPolicy, with_retry
from ..shop import PersistentWorld


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        for label, wrap in (("model retries", False), ("code retries", True)):
            world = PersistentWorld(Path(tmp) / f"{wrap}.json", faults={"issue_refund": 2})
            tools = world.tools()
            waits: list[float] = []
            if wrap:
                policy = RetryPolicy()
                tools = [with_retry(t, policy, sleep=waits.append, rng=random.Random(7)) for t in tools]
            run = run_agent(refund_model(), tools, TASK, system=SYSTEM_PROMPT)
            errors = sum(s.is_error for s in run.steps)
            print(f"{label:<14} model calls {run.model_calls}  errors shown to the model {errors}  "
                  f"input tokens {run.input_tokens}  backoff {sum(waits):.2f}s  refunded ${world.paid('A-1008'):.2f}")


if __name__ == "__main__":
    main()
