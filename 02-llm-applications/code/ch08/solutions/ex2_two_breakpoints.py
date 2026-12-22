"""Exercise 2: Kvartal's instructions grow to 4,000 tokens and are the same for
every filing. Add a second breakpoint so they are shared across filings.

Run from the code/ folder:  python -m ch08.solutions.ex2_two_breakpoints
"""

from ch08.cache_sim import Block, replay, total
from ch08.kvartal import ANSWER_TOKENS, filing, question
from ch08.pricing import OPUS, cost


def requests(instruction_cache: str) -> list:
    """Three analysts, three different filings, four questions each, interleaved."""
    out = []
    for q in range(4):
        for a, name in enumerate(("filing-A", "filing-B", "filing-C")):
            at = q * 90 + a * 20
            # A longer-lived entry must come before a shorter-lived one, which it does here.
            blocks = [Block("Kvartal instructions v13", 4_000, instruction_cache), filing(name, cache="5m"),
                      question(f"{name} question {q}")]
            out.append((at, blocks, ANSWER_TOKENS))
    return out


def main() -> None:
    print(f"{'breakpoints':<38}{'written':>9}{'read':>9}{'cost':>9}")
    for label, marker in (("after the filing only", ""), ("after instructions (1h) and filing", "1h")):
        t = total(replay(requests(marker)))
        print(f"{label:<38}{t.cache_write_5m + t.cache_write_1h:>9,}{t.cache_read:>9,}{cost(t, OPUS):>9.4f}")


if __name__ == "__main__":
    main()
