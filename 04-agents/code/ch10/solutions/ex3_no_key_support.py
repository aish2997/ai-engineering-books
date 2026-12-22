"""Exercise 3: a provider with no idempotency keys. Record the intent, then check before paying.

    python -m ch10.solutions.ex3_no_key_support

The key travels in a field the provider stores and lets you search (here the
refund's `reason`). Before paying, look for a refund that already carries it.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from ..shop import PersistentWorld, Timeout


def find_refund(world: PersistentWorld, key: str) -> dict[str, Any] | None:
    """Stands in for the provider's "list refunds for this order" endpoint."""
    return next((r for r in world.refunds if r["reason"].endswith(f"[ref {key}]")), None)


def refund_once(world: PersistentWorld, key: str, order_id: str, amount: float, reason: str) -> dict[str, Any]:
    existing = find_refund(world, key)
    if existing:
        return {**existing, "replayed": True}
    return world.issue_refund(order_id, amount, f"{reason} [ref {key}]")


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        world = PersistentWorld(Path(tmp) / "p.json", lost_responses=1)
        args = ("T-5001:step-2", "A-1008", 50.15, "opened webcam, 15% restocking fee")
        try:
            refund_once(world, *args)
        except Timeout as exc:
            print(f"attempt 1: {exc}")
        result = refund_once(world, *args)
        print(f"attempt 2: {result['refund_id']} replayed={result.get('replayed', False)}")
        print(f"refunded: ${world.paid('A-1008'):.2f}")
        assert world.paid("A-1008") == 50.15
        print("Limit: two workers that check at the same moment both see nothing and both pay.")
        print("Check-then-act needs a lock or a unique constraint on the key; a provider-side key has one.")


if __name__ == "__main__":
    main()
