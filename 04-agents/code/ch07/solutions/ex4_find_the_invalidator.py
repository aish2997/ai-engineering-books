"""Exercise 4: given two consecutive requests, find where the shared prefix ends.

Run from the code/ folder:  python -m ch07.solutions.ex4_find_the_invalidator
"""

from __future__ import annotations

from typing import Sequence

from common import estimate_tokens

from ..context import clear_old_results
from ..fixes import CONFIGS, run_config
from ..loop import render

NAMES = ["tool definitions", "system prompt"]


def first_divergence(previous: Sequence[str], current: Sequence[str]) -> str:
    """Describe the first block of `previous` that `current` does not repeat exactly."""
    for i, (old, new) in enumerate(zip(previous, current)):
        if old != new:
            at = next(k for k in range(min(len(old), len(new)) + 1) if old[:k + 1] != new[:k + 1])
            label = NAMES[i] if i < 2 else f"message {i - 1}"
            wasted = sum(estimate_tokens(b) for b in previous[i:])
            return f"diverges in {label} at character {at}: {old[at:at + 40]!r} became {new[at:at + 40]!r}; {wasted:,} cached tokens after it are lost"
    return "the previous request is an exact prefix of this one: full cache read"


def main() -> None:
    result = run_config(CONFIGS[1])
    calls = result.out.calls
    print("append-only:        ", first_divergence(calls[19].blocks, calls[20].blocks))
    stamped = [calls[i].blocks[:1] + [f"Now: 10:{i}:00\n" + calls[i].blocks[1]] + calls[i].blocks[2:] for i in (19, 20)]
    print("timestamp in system:", first_divergence(*stamped))
    # Rebuild two consecutive requests as rolling clearing would have sent them.
    messages = result.out.run.messages
    views = [[*calls[0].blocks[:2], *map(render, clear_old_results(messages[: 1 + 2 * n], keep=5))] for n in (19, 20)]
    print("clearing every call:", first_divergence(*views))


if __name__ == "__main__":
    main()
