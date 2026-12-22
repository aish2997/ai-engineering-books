"""Every failure mode once, as the calling code sees it.

Run from code/:  python -m ch14.failure_tour
"""
from __future__ import annotations

from ch14.clock import SimClock
from ch14.errors import ModelError
from ch14.faulty import FaultyModel
from ch14.helpline import SYSTEM, scripted_helpline
from ch14.resilient import check_reply
from common.llm import user

FAULTS = [None, "hang", "slow", "rate_limit", "overloaded", "auth", "refusal", "truncated", "invalid"]


def main() -> None:
    print(f"{'fault':<11} {'seconds':>7}  {'what the caller gets':<46} retry?")
    for fault in FAULTS:
        clock = SimClock()
        model = FaultyModel(scripted_helpline(), clock, faults=[fault])
        retry = "-"
        try:
            reply = model.chat([user("How long does a refund take?")], system=SYSTEM, timeout=10.0)
            seen = f"stop_reason={reply.stop_reason} text={reply.text[:22]!r}"
            try:
                check_reply(reply)
            except ModelError as problem:
                seen, retry = f"stop_reason={reply.stop_reason} -> check: {problem}", "yes" if problem.retryable else "no"
        except ModelError as error:
            seen, retry = f"{type(error).__name__}: {error}", "yes" if error.retryable else "no"
        print(f"{str(fault):<11} {clock.now:>7.1f}  {seen:<46} {retry}")


if __name__ == "__main__":
    main()
