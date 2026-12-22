"""Prompt caching in the Buildr loop: what is read, what is written, what it costs.

Run from the code/ folder:  python -m ch07.cache_demo
"""

from __future__ import annotations

import json
from typing import Sequence

from .caching import OPUS_5_5, Usage, input_cost, replay
from .fixes import CONFIGS, run_config

Requests = list[list[str]]


def report(label: str, usages: Sequence[Usage]) -> None:
    total = sum(u.total for u in usages)
    read = sum(u.read for u in usages)
    plain, cached = input_cost(usages, OPUS_5_5, cached=False), input_cost(usages, OPUS_5_5)
    print(f"{label:<42} {total:>9,} {read / total:>6.0%}   ${plain:>6.3f}   ${cached:>6.3f}   {cached / plain:>5.0%}")


def main() -> None:
    runs = {c.name: run_config(c) for c in CONFIGS}
    requests: dict[str, Requests] = {name: [record.blocks for record in r.out.calls] for name, r in runs.items()}
    lean = requests["1 lean tool results"]

    print("Configuration 1, request by request (tokens):")
    print("request    total   cache read   cache write   full price")
    usages = replay(lean)
    for number, u in enumerate(usages, start=1):
        if number <= 5 or number == len(usages):
            print(f"{number:>7} {u.total:>8,} {u.read:>12,} {u.write:>13,} {u.uncached:>12,}")

    print("\nInput cost of the whole run at $4 per million tokens (write 1.25x, read 0.05x):")
    print(f"{'configuration':<42} {'tokens':>9} {'read':>6}   {'no cache':>7}   {'cached':>7}   {'ratio':>5}")
    for name in ("0 first version", "1 lean tool results", "2 + clear old results, every call", "3 + clear old results, in batches", "5 + compaction, structured summary"):
        report(name, replay(requests[name]))

    print("\nThe same run (configuration 1) with the prefix disturbed:")
    print(f"{'what changed':<42} {'tokens':>9} {'read':>6}   {'no cache':>7}   {'cached':>7}   {'ratio':>5}")
    report("nothing", usages)
    stamped = [[blocks[0], f"Current time: 2026-12-01T10:{n:02d}:07Z\n{blocks[1]}", *blocks[2:]] for n, blocks in enumerate(lean)]
    report("a timestamp in the system prompt", replay(stamped))
    reordered = [[_reverse_tools(blocks[0]), *blocks[1:]] if n >= 20 else blocks for n, blocks in enumerate(lean)]
    report("tool list reordered once, at request 21", replay(reordered))
    report("a 10-minute pause before request 21", replay(lean, pauses={21: 600}))


def _reverse_tools(tools_json: str) -> str:
    return json.dumps(list(reversed(json.loads(tools_json))))


if __name__ == "__main__":
    main()
