"""A clock that only moves when the code says so, so no test or replay really waits."""
from __future__ import annotations


class SimClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def sleep(self, seconds: float) -> None:
        self.now += max(0.0, seconds)


def mmss(seconds: float) -> str:
    return f"{int(seconds) // 60:02d}:{int(seconds) % 60:02d}"
