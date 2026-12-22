"""Eight questions about one filing, 40 seconds apart, under four prompt layouts.

Run from the code/ folder:  python -m ch08.timestamp_demo
"""

from __future__ import annotations

from typing import Callable, Sequence

from ch08.cache_sim import Block, auto, replay, total
from ch08.kvartal import ANSWER_TOKENS, QUESTIONS, clock, filing, instructions, question
from ch08.pricing import OPUS, Usage, cost

Layout = Callable[[float, str], Sequence[Block]]


def no_caching(at: float, q: str) -> Sequence[Block]:
    return [Block(clock(at)), instructions(), filing(), question(q)]


def timestamp_first(at: float, q: str) -> Sequence[Block]:
    """A breakpoint after the filing, but the clock is the first thing in the prompt."""
    return [Block(clock(at)), instructions(), filing(cache="5m"), question(q)]


def automatic(at: float, q: str) -> Sequence[Block]:
    """Stable content first, but the only breakpoint sits after the question."""
    return auto([instructions(), filing(), question(q, prefix=clock(at) + "\n")])


def stable_first(at: float, q: str) -> Sequence[Block]:
    """Stable content first, breakpoint at the end of it, the clock moved next to the question."""
    return [instructions(), filing(cache="5m"), question(q, prefix=clock(at) + "\n")]


LAYOUTS = [("no caching", no_caching), ("timestamp first + breakpoint", timestamp_first),
           ("breakpoint after the question", automatic), ("stable first + breakpoint", stable_first)]


def run(layout: Layout, gap: float = 40.0) -> list[Usage]:
    return replay([(i * gap, layout(i * gap, q), ANSWER_TOKENS) for i, q in enumerate(QUESTIONS)])


def main() -> None:
    print("Per-request usage with the breakpoint after the filing:\n")
    for name, layout in (LAYOUTS[1], LAYOUTS[3]):
        print(f"  {name}")
        print(f"    {'req':>3}{'uncached':>10}{'written':>10}{'read':>10}")
        for i, u in enumerate(run(layout)[:3], start=1):
            print(f"    {i:>3}{u.input:>10,}{u.cache_write_5m:>10,}{u.cache_read:>10,}")
        print("    ...")

    base = cost(total(run(no_caching)), OPUS)
    print(f"\n{'layout':<32}{'uncached':>10}{'written':>10}{'read':>10}{'cost':>9}{'vs none':>9}")
    for name, layout in LAYOUTS:
        t = total(run(layout))
        dollars = cost(t, OPUS)
        print(f"{name:<32}{t.input:>10,}{t.cache_write_5m:>10,}{t.cache_read:>10,}{dollars:>9.4f}{dollars / base:>8.0%}")


if __name__ == "__main__":
    main()
