"""Exercise 3: given two logged requests, report the first block where they
differ. That block is what broke the cache.

Run from the code/ folder:  python -m ch08.solutions.ex3_find_invalidator
"""

from __future__ import annotations

import json
from typing import Sequence

from ch08.cache_sim import Block


def first_difference(previous: Sequence[Block], current: Sequence[Block]) -> str:
    tokens = 0
    for i, (a, b) in enumerate(zip(previous, current)):
        if a.text != b.text:
            return (f"block {i} differs after {tokens:,} identical tokens:\n"
                    f"    was: {a.text[:70]}\n    now: {b.text[:70]}")
        tokens += a.size
    return f"the first {tokens:,} tokens are identical; the requests differ only in what was appended"


def render(tools: dict, system: str, messages: list[str], sort_keys: bool) -> list[Block]:
    return [Block(json.dumps(tools, sort_keys=sort_keys), 900), Block(system, 1_800)] + [Block(m, 200) for m in messages]


def main() -> None:
    system = "Helpline system prompt and policy"
    tools_monday = {"lookup_order": {"description": "Look up an order."}, "issue_refund": {"description": "Refund an order."}}
    # The same tools, built in a different order by a refactored registry.
    tools_tuesday = {"issue_refund": {"description": "Refund an order."}, "lookup_order": {"description": "Look up an order."}}
    history = ["user: Where is order A-1001?", "assistant: It shipped Monday.", "user: When will it arrive?"]

    print("unsorted tool serialisation:")
    print("  " + first_difference(render(tools_monday, system, history[:1], False), render(tools_tuesday, system, history, False)))
    print("sorted tool serialisation:")
    print("  " + first_difference(render(tools_monday, system, history[:1], True), render(tools_tuesday, system, history, True)))


if __name__ == "__main__":
    main()
