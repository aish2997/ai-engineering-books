"""Exercise 4: give `ask` a limit on the total time it may spend waiting.

A user in a chat window will not wait 30 seconds for three retries. This
version stops retrying when the next wait would take the total over a budget.

Run from the code/ folder:  python -m ch02.solutions.ex4_wait_budget
"""

from __future__ import annotations

from typing import Any, Callable

from ch02.helpline import SYSTEM, scripted_helpline
from ch02.sim import FlakyModel, ModelError, OverloadedError, RateLimitError
from common import Reply, user


def ask_within(
    model: Any,
    question: str,
    system: str,
    wait_budget: float,
    sleep: Callable[[float], None],
    max_attempts: int = 5,
) -> Reply:
    waited = 0.0
    for attempt in range(1, max_attempts + 1):
        try:
            return model.chat([user(question)], system=system)
        except ModelError as error:
            wait = getattr(error, "retry_after", None) or 2 ** (attempt - 1)
            if not error.retryable or attempt == max_attempts or waited + wait > wait_budget:
                raise
            sleep(wait)
            waited += wait
    raise AssertionError("unreachable")


def main() -> None:
    question = "How long does standard shipping take?"
    for label, failures in [
        ("two short failures", [OverloadedError("overloaded"), OverloadedError("overloaded")]),
        ("rate limit asking for 30s", [RateLimitError("rate limit exceeded", retry_after=30)]),
    ]:
        waits: list[float] = []
        model = FlakyModel(scripted_helpline(), failures=failures)
        try:
            reply = ask_within(model, question, SYSTEM, wait_budget=8, sleep=waits.append)
            print(f"{label}: answered after {model.attempts} attempts, waited {waits} -> {reply.text}")
        except ModelError as error:
            print(f"{label}: gave up after {model.attempts} attempt(s), waited {waits} -> {type(error).__name__}")


if __name__ == "__main__":
    main()
