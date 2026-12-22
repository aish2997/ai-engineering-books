"""How much of each request repeats the start of the previous one, word for word?

Prompt caching (chapter 8) only discounts that repeated start. This script
measures it for each history strategy.

Run from the code/ folder:  python -m ch07.cache_prefix
"""

from __future__ import annotations

import json

from common import estimate_tokens

from ch07.chat import TOOLS, Request, Run, message_text, run_chat
from ch07.strategies import ChunkedWindow, Full, PinnedWindow, TokenWindow, memory_note_window


def segments(request: Request) -> list[str]:
    """The request as the provider lays it out: tools, system blocks, then messages."""
    return [json.dumps(TOOLS)] + request.system + [f"{m['role']}: {message_text(m)}" for m in request.messages]


def shared_prefix_tokens(previous: Request, current: Request) -> int:
    shared = 0
    for a, b in zip(segments(previous), segments(current)):
        if a != b:
            break
        shared += estimate_tokens(b)
    return shared


def reuse(run: Run) -> tuple[float, int]:
    """Share of all input tokens that repeat the previous request's start,
    and the number of requests where the conversation part was not reused at all."""
    requests = [r for log in run.logs for r in log.requests]
    reused = total = cold = 0
    for previous, current in zip(requests, requests[1:]):
        shared = shared_prefix_tokens(previous, current)
        fixed = estimate_tokens(json.dumps(TOOLS)) + sum(estimate_tokens(b) for b in current.system)
        reused += shared
        total += sum(estimate_tokens(s) for s in segments(current))
        cold += shared <= fixed
    return reused / total, cold


def main() -> None:
    print(f"{'strategy':<28}{'reusable prefix':>16}{'requests with no history reuse':>34}")
    for strategy in [Full(), TokenWindow(), ChunkedWindow(), PinnedWindow(), memory_note_window()]:
        run = run_chat(strategy)
        share, cold = reuse(run)
        n = sum(len(log.requests) for log in run.logs) - 1
        print(f"{run.name:<28}{share:>15.0%}{cold:>27} of {n}")


if __name__ == "__main__":
    main()
