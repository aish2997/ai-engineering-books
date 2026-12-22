"""A stream that dies halfway, and what the user sees with and without handling.

Run from code/:  python -m ch14.stream_demo
"""
from __future__ import annotations

from typing import Iterator

from ch14.clock import SimClock
from ch14.errors import StreamInterrupted
from ch14.faulty import FaultyModel
from ch14.helpline import SYSTEM, scripted_helpline
from common.llm import user

QUESTION = [user("Is shipping free on a $60 order?")]


def stream_with_recovery(model: FaultyModel, attempts: int = 2) -> Iterator[tuple[str, str]]:
    """Yield ("text", chunk) events; on a broken stream yield ("reset", "") and start again."""
    for attempt in range(1, attempts + 1):
        try:
            for chunk in model.stream(QUESTION, system=SYSTEM, timeout=10):
                yield "text", chunk
            yield "done", ""
            return
        except StreamInterrupted:
            # The partial text is not an answer. Tell the UI to discard it.
            yield ("reset", "") if attempt < attempts else ("failed", "")


def main() -> None:
    model = FaultyModel(scripted_helpline(), SimClock(), faults=["stream_dies"])
    shown = ""
    try:
        for chunk in model.stream(QUESTION, system=SYSTEM):
            shown += chunk
    except StreamInterrupted as error:
        print(f"unhandled: the user is left looking at {shown!r}")
        assert error.partial == shown

    model = FaultyModel(scripted_helpline(), SimClock(), faults=["stream_dies"])
    shown = ""
    for kind, chunk in stream_with_recovery(model):
        if kind == "text":
            shown += chunk
        elif kind == "reset":
            print(f"handled:   stream broke after {shown!r}; UI cleared, retrying")
            shown = ""
        elif kind == "failed":
            shown = "Sorry, the answer was interrupted. Please ask again."
    print(f"handled:   the user ends with {shown!r}")


if __name__ == "__main__":
    main()
