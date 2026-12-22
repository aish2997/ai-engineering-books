"""Exercise 3: refuse to resume a conversation whose stored history is broken.

A crash between "save the assistant's tool call" and "save the tool result"
leaves a history that every later request would be rejected for. Detect it on
load and repair it by dropping the unfinished turn.

Run from the code/ folder:  python -m ch07.solutions.ex3_resume_guard
"""

from common import Message

from ch07.chat import InvalidRequest, load_chat, run_chat, validate_request
from ch07.strategies import Full, flatten, split_turns


def repair(history: list[Message]) -> tuple[list[Message], int]:
    """Drop trailing turns until the history validates. Returns (history, turns dropped)."""
    turns = split_turns(history)
    dropped = 0
    while turns:
        try:
            validate_request(flatten(turns))
            break
        except InvalidRequest:
            turns.pop()
            dropped += 1
    return flatten(turns), dropped


def main() -> None:
    history = run_chat(Full(), load_chat()[:3]).history
    crashed = history[:-2]  # the process died after storing the tool call, before the result
    print(f"stored messages: {len(crashed)}; the last one is the assistant's tool call")
    try:
        validate_request(crashed)
    except InvalidRequest as exc:
        print(f"on load: {exc}")
    repaired, dropped = repair(crashed)
    validate_request(repaired)
    print(f"repaired: dropped {dropped} unfinished turn, {len(repaired)} messages remain, history validates")


if __name__ == "__main__":
    main()
