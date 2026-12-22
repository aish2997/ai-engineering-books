"""Kvartal's monthly bill before and after: prompt caching for the Q&A
feature, a batch job for the nightly summaries.

The traffic is invented (seeded, so the output never changes). The prices are
the documented ones in ch08/pricing.py.

Run from the code/ folder:  python -m ch08.kvartal_bill
"""

from __future__ import annotations

import random
from typing import Callable, Sequence

from ch08.cache_sim import Block, replay, total
from ch08.kvartal import ANSWER_TOKENS, FILING_TOKENS, INSTRUCTIONS_TOKENS, clock, filing, instructions, question
from ch08.pricing import OPUS, PRICES_CHECKED, Usage, cost

DAYS = 30
SESSIONS_PER_DAY = 400
QUESTIONS_PER_SESSION = 10
FILINGS = 150
SUMMARIES_PER_NIGHT = 900
SUMMARY_TOKENS = 700

Question = tuple[float, str, str]  # seconds since 09:00, filing name, question text


def one_day(seed: int = 7) -> list[Question]:
    """An analyst opens a filing and asks ten questions. Most follow-ups come
    within three minutes; one in five comes after a 6-25 minute pause."""
    rng = random.Random(seed)
    out: list[Question] = []
    for s in range(SESSIONS_PER_DAY):
        name = f"filing-{min(rng.randrange(FILINGS), rng.randrange(FILINGS)):03d}"  # skewed towards popular filings
        at = rng.uniform(0, 8 * 3600)
        for q in range(QUESTIONS_PER_SESSION):
            out.append((at, name, f"session {s} question {q}"))
            at += rng.uniform(360, 1500) if rng.random() < 0.2 else rng.uniform(30, 180)
    return sorted(out)


def simulate(day: Sequence[Question], layout: Callable[[float, str, str], Sequence[Block]]) -> Usage:
    return total(replay([(at, layout(at, name, q), ANSWER_TOKENS) for at, name, q in day]))


LAYOUTS = [
    ("before: no caching", lambda at, name, q: [Block(clock(at)), instructions(), filing(name), question(q)]),
    ("attempt 1: breakpoint, timestamp first",
     lambda at, name, q: [Block(clock(at)), instructions(), filing(name, cache="5m"), question(q)]),
    ("attempt 2: stable first, 5-minute cache",
     lambda at, name, q: [instructions(), filing(name, cache="5m"), question(q, prefix=clock(at))]),
    ("attempt 3: stable first, 1-hour cache",
     lambda at, name, q: [instructions(), filing(name, cache="1h"), question(q, prefix=clock(at))]),
]


def main() -> None:
    day = one_day()
    print(f"Q&A: {len(day):,} questions a day over {len({n for _, n, _ in day})} filings, "
          f"{DAYS} days, {OPUS.model}, prices checked {PRICES_CHECKED}\n")
    print(f"{'layout':<42}{'uncached':>12}{'written':>12}{'read':>13}{'hit rate':>10}{'per month':>12}")
    monthly: dict[str, float] = {}
    for name, layout in LAYOUTS:
        u = simulate(day, layout)
        written = u.cache_write_5m + u.cache_write_1h
        monthly[name] = cost(u, OPUS) * DAYS
        print(f"{name:<42}{u.input:>12,}{written:>12,}{u.cache_read:>13,}"
              f"{u.cache_read / u.prompt_tokens:>10.0%}{monthly[name]:>12,.0f}")

    nightly = Usage(input=SUMMARIES_PER_NIGHT * (INSTRUCTIONS_TOKENS + FILING_TOKENS),
                    output=SUMMARIES_PER_NIGHT * SUMMARY_TOKENS)
    standard, batch = cost(nightly, OPUS) * DAYS, cost(nightly, OPUS, batch=True) * DAYS
    print(f"\nNightly summaries: {SUMMARIES_PER_NIGHT} filings a night\n")
    print(f"{'standard API, one call per filing':<42}{standard:>12,.0f}")
    print(f"{'Batch API':<42}{batch:>12,.0f}")

    qa_before = monthly[LAYOUTS[0][0]]
    qa_after = min(monthly[LAYOUTS[2][0]], monthly[LAYOUTS[3][0]])
    print(f"\n{'monthly bill':<24}{'before':>10}{'after':>10}")
    print(f"{'Q&A':<24}{qa_before:>10,.0f}{qa_after:>10,.0f}")
    print(f"{'nightly summaries':<24}{standard:>10,.0f}{batch:>10,.0f}")
    print(f"{'total':<24}{qa_before + standard:>10,.0f}{qa_after + batch:>10,.0f}"
          f"   ({1 - (qa_after + batch) / (qa_before + standard):.0%} lower)")


if __name__ == "__main__":
    main()
