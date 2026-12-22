"""Three timeouts and what retrying each one does. Run: python -m ch10.retry_demo"""

from __future__ import annotations

import random
import tempfile
from pathlib import Path

from agentkit import ToolError

from .retry import RetryPolicy, call_with_retry
from .shop import PersistentWorld

POLICY = RetryPolicy()
REFUND = {"order_id": "A-1008", "amount": 50.15, "reason": "opened webcam, 15% restocking fee"}


def attempt(title: str, world: PersistentWorld, **refund: object) -> None:
    print(title)
    waits: list[float] = []
    try:
        result = call_with_retry(lambda: world.issue_refund(**refund), POLICY, sleep=waits.append,
                                 rng=random.Random(7), log=lambda text: print(f"  {text}"))
        print(f"  ok: {result['refund_id']}" + (" (replayed by the provider)" if result.get("replayed") else ""))
    except ToolError as exc:
        print(f"  failed, not retried: {exc}" if not waits else f"  failed: {exc}")
    print(f"  waited {sum(waits):.2f}s in total; provider has paid ${world.paid('A-1008'):.2f} on A-1008\n")


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        print("delays for attempts 1-6 without jitter:",
              [RetryPolicy(jitter=0).delay(n, random.Random(0)) for n in range(1, 7)], "\n")

        attempt("1. the provider is down for two calls (fails before anything changes)",
                PersistentWorld(path / "a.json", faults={"issue_refund": 2}), **REFUND)

        attempt("2. a request that can never succeed (amount above the order total)",
                PersistentWorld(path / "b.json"), **{**REFUND, "amount": 500.00})

        attempt("3. the payment goes through but the response is lost; retried with no key",
                PersistentWorld(path / "c.json", lost_responses=1), **REFUND)

        attempt("4. the same lost response; retried with an idempotency key",
                PersistentWorld(path / "d.json", lost_responses=1), **REFUND, idempotency_key="T-5001:step-2")


if __name__ == "__main__":
    main()
