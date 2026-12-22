"""Exercise 2: when the output limit cuts an answer off, retry with a higher limit.

Run from the code/ folder:  python -m ch02.solutions.ex2_retry_truncated
"""

from __future__ import annotations

from typing import Any

from ch02.helpline import SYSTEM, scripted_helpline
from ch02.sim import CappedModel
from common import Reply, user


def complete_answer(model: Any, question: str, system: str, max_tokens: int, ceiling: int) -> tuple[Reply, list[int]]:
    """Double `max_tokens` until the reply finishes or the ceiling is reached."""
    tried: list[int] = []
    while True:
        tried.append(max_tokens)
        reply = model.chat([user(question)], system=system, max_tokens=max_tokens)
        if reply.stop_reason != "max_tokens" or max_tokens >= ceiling:
            return reply, tried
        max_tokens = min(max_tokens * 2, ceiling)


def main() -> None:
    model = CappedModel(scripted_helpline())
    reply, tried = complete_answer(model, "What is your return policy?", SYSTEM, max_tokens=20, ceiling=400)
    print(f"limits tried: {tried}")
    print(f"final stop_reason: {reply.stop_reason}, {reply.output_tokens} output tokens")
    print(f"text: {reply.text}")
    wasted = sum(tried[:-1])
    print(f"output tokens paid for and thrown away in the truncated attempts: {wasted}")

    reply, tried = complete_answer(model, "What is your return policy?", SYSTEM, max_tokens=20, ceiling=40)
    print(f"\nwith a ceiling of 40: limits tried {tried}, final stop_reason: {reply.stop_reason}")


if __name__ == "__main__":
    main()
