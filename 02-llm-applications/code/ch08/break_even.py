"""When does caching pay for itself?

Run from the code/ folder:  python -m ch08.break_even
"""

from __future__ import annotations

from ch08.cache_sim import replay, total
from ch08.kvartal import ANSWER_TOKENS, QUESTIONS, filing, instructions, question
from ch08.pricing import HAIKU, OPUS, PRICES_CHECKED, SONNET, Price, Usage, cost


def relative_cost(n: int, write: float, read: float) -> float:
    """Cost of a prefix sent n times within the lifetime, as a share of sending it uncached n times."""
    return (write + (n - 1) * read) / n


def break_even_hit_rate(write: float, read: float) -> float:
    """Share of requests that must be cache reads for caching to cost the same as not caching."""
    return (write - 1) / (write - read)


def spaced(gap_minutes: float, ttl: str) -> Usage:
    blocks = lambda q: [instructions(), filing(cache=ttl), question(q)]
    return total(replay([(i * gap_minutes * 60, blocks(q), ANSWER_TOKENS) for i, q in enumerate(QUESTIONS)]))


def main() -> None:
    print(f"Cost of a shared prefix relative to no caching (prices checked {PRICES_CHECKED})\n")
    print(f"{'model':<20}{'lifetime':>9}{'write':>7}{'read':>7}   " + "".join(f"{'n=' + str(n):>7}" for n in (1, 2, 3, 5, 10, 50))
          + f"{'hit rate to break even':>25}")
    for price in (OPUS, SONNET, HAIKU):
        for ttl, write_price in (("5 min", price.cache_write_5m), ("1 hour", price.cache_write_1h)):
            w, r = write_price / price.input, price.read_multiplier
            cells = "".join(f"{relative_cost(n, w, r):>7.0%}" for n in (1, 2, 3, 5, 10, 50))
            print(f"{price.model:<20}{ttl:>9}{w:>6.2f}x{r:>6.3f}x  {cells}{break_even_hit_rate(w, r):>24.0%}")

    print("\nEight questions on one filing, at different spacings, on " + OPUS.model + ":\n")
    none = cost(Usage(input=8 * 30_640, output=8 * ANSWER_TOKENS), OPUS)
    print(f"{'gap between questions':<24}{'lifetime':>9}{'written':>10}{'read':>10}{'cost':>9}{'vs none':>9}")
    for gap in (1, 4, 6, 20, 90):
        for ttl in ("5m", "1h"):
            t = spaced(gap, ttl)
            dollars = cost(t, OPUS)
            print(f"{str(gap) + ' min':<24}{ttl:>9}{t.cache_write_5m + t.cache_write_1h:>10,}{t.cache_read:>10,}"
                  f"{dollars:>9.4f}{dollars / none:>8.0%}")


if __name__ == "__main__":
    main()
