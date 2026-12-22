"""Exercise 2: stop an agent from paying for the same search twice.

The guard sits in the tool layer: an identical call returns a short reminder
instead of the results, and does not count as new information.

Run from code/:  python -m ch11.solutions.ex2_repeat_guard
"""

import json
from typing import Any

from common import ScriptedModel, call

from ..agent import run_agent
from ..tools import Library


class GuardedLibrary(Library):
    def __init__(self) -> None:
        super().__init__()
        self.seen: set[str] = set()
        self.repeats = 0

    def run(self, name: str, args: dict[str, Any]) -> str:
        key = name + json.dumps(args, sort_keys=True)
        if key in self.seen:
            self.repeats += 1
            raise ValueError("You already made this exact call; its result is above. Change the query or answer.")
        self.seen.add(key)
        return super().run(name, args)


def main() -> None:
    stuck = ScriptedModel.replay([call("search", query="dividend", company="NORD")] * 4
                                 + ["The board proposes a dividend of SEK 6.25 per share [NORD-2025-Q4]."])
    library = GuardedLibrary()
    run = run_agent(stuck, "What dividend did Nordholm propose?", library)
    print(f"tool calls requested: {len(run.trace)}, searches executed: {run.searches}, repeats refused: {library.repeats}")
    print("tokens:", f"{run.tokens:,}")

    stuck = ScriptedModel.replay([call("search", query="dividend", company="NORD")] * 4 + ["..."])
    plain = run_agent(stuck, "What dividend did Nordholm propose?", Library())
    print(f"without the guard: searches executed: {plain.searches}, tokens: {plain.tokens:,}")


if __name__ == "__main__":
    main()
