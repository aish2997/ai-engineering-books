"""Deterministic assignment of users to experiment variants.

Run from the code/ folder:  python -m ch13.assign
"""

from __future__ import annotations

import hashlib
from collections import Counter


def bucket(unit_id: str, salt: str, buckets: int = 10_000) -> int:
    """A stable number in [0, buckets) for this id. Same input, same bucket, on any machine."""
    digest = hashlib.sha256(f"{salt}:{unit_id}".encode()).hexdigest()
    return int(digest[:12], 16) % buckets


def assign(user_id: str, experiment: str, treatment_share: float = 0.5) -> str:
    """The experiment name is the salt, so each experiment shuffles users afresh."""
    return "treatment" if bucket(user_id, experiment) < treatment_share * 10_000 else "control"


def sampled(trace_id: str, rate: float, salt: str = "online-scoring") -> bool:
    """The same trick picks a stable sample of traces: about `rate` of them."""
    return bucket(trace_id, salt) < rate * 10_000


def main() -> None:
    users = [f"u{i:04d}" for i in range(1200)]
    first = {u: assign(u, "retrieval-v2") for u in users}
    print("retrieval-v2:", dict(Counter(first.values())))
    print("same answer when asked again:", all(assign(u, "retrieval-v2") == first[u] for u in users))

    other = {u: assign(u, "answer-style-v3") for u in users}
    both = Counter((first[u], other[u]) for u in users)
    print("overlap with a second experiment, answer-style-v3:")
    for (a, b), n in sorted(both.items()):
        print(f"  {a:<10} in the first, {b:<10} in the second: {n}")

    print("10% rollout:", dict(Counter(assign(u, "retrieval-v2", 0.10) for u in users)))
    ramp = [u for u in users if assign(u, "retrieval-v2", 0.10) == "treatment"]
    print("users in the 10% rollout who stay in treatment at 50%:",
          sum(assign(u, "retrieval-v2", 0.5) == "treatment" for u in ramp), "of", len(ramp))


if __name__ == "__main__":
    main()
