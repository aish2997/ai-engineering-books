"""A thin function of your own around the model call.

Everything the rest of the application needs from a model call goes through
`ask`: build the request, call, retry what is worth retrying, check the stop
reason, and account for tokens and cost. Swapping providers later means
changing the model object passed in, not the callers.

Run from the code/ folder:  python -m ch02.client
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from ch02.cost import cost_usd
from ch02.helpline import SYSTEM, scripted_helpline
from ch02.sim import (
    AuthenticationError,
    CappedModel,
    ContextTooLongError,
    FlakyModel,
    ModelError,
    OverloadedError,
    RateLimitError,
)
from common import Message, user


@dataclass
class Answer:
    text: str
    complete: bool  # False when the output limit cut the answer off
    stop_reason: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    attempts: int


def ask(
    model: Any,
    question: str,
    *,
    system: str = "",
    history: Sequence[Message] = (),
    max_tokens: int = 16000,
    max_attempts: int = 3,
    sleep: Callable[[float], None] = time.sleep,
) -> Answer:
    """Send one user question (plus earlier turns) and return a checked answer."""
    messages = [*history, user(question)]
    for attempt in range(1, max_attempts + 1):
        try:
            reply = model.chat(messages, system=system, max_tokens=max_tokens)
        except ModelError as error:
            if not error.retryable or attempt == max_attempts:
                raise  # authentication, invalid request, or out of attempts: the caller must know
            # Wait as long as the API asked, otherwise 1s, 2s, 4s... Chapter 14 refines this.
            wait = getattr(error, "retry_after", None) or 2 ** (attempt - 1)
            sleep(wait)
            continue
        if reply.stop_reason == "refusal":
            text = "I can't help with that here. I can connect you to a human agent."
        else:
            text = reply.text
        return Answer(
            text=text,
            complete=reply.stop_reason == "end_turn",
            stop_reason=reply.stop_reason,
            input_tokens=reply.input_tokens,
            output_tokens=reply.output_tokens,
            cost_usd=cost_usd(reply),
            attempts=attempt,
        )
    raise AssertionError("unreachable")


def main() -> None:
    waits: list[float] = []
    question = "How long does standard shipping take?"

    print("1. A normal call")
    answer = ask(scripted_helpline(), question, system=SYSTEM, sleep=waits.append)
    print(f"   {answer}\n")

    print("2. Rate limited once, then overloaded once, then fine")
    flaky = FlakyModel(
        scripted_helpline(),
        failures=[RateLimitError("rate limit exceeded", retry_after=3), OverloadedError("overloaded")],
    )
    answer = ask(flaky, question, system=SYSTEM, sleep=waits.append)
    print(f"   attempts: {answer.attempts}, waited: {waits} seconds, text: {answer.text}\n")

    print("3. A bad API key is not retried")
    bad_key = FlakyModel(scripted_helpline(), failures=[AuthenticationError("invalid x-api-key")])
    try:
        ask(bad_key, question, system=SYSTEM, sleep=waits.append)
    except AuthenticationError as error:
        print(f"   AuthenticationError after {bad_key.attempts} attempt: {error}\n")

    print("4. A prompt longer than the context window is not retried either")
    small_window = FlakyModel(scripted_helpline(), context_window=200)
    try:
        ask(small_window, question, system=SYSTEM, sleep=waits.append)
    except ContextTooLongError as error:
        print(f"   ContextTooLongError after {small_window.attempts} attempt: {error}\n")

    print("5. An answer cut off by the output limit is flagged")
    answer = ask(CappedModel(scripted_helpline()), "What is your return policy?", system=SYSTEM, max_tokens=30)
    print(f"   complete: {answer.complete}, stop_reason: {answer.stop_reason}, text: {answer.text!r}")


if __name__ == "__main__":
    main()
