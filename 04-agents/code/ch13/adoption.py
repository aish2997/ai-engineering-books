"""Is the internal agent being used? Four weeks of review decisions, summarised per week.

The review log is generated with a fixed seed. Every figure in it, including
the 45-minute manual baseline, is the book's illustration.

Run from the code/ folder:  python -m ch13.adoption
"""

from __future__ import annotations

import random
from collections import Counter
from statistics import median

ANALYSTS = ["amira", "ben", "chen", "dalia", "erik", "farah"]
MANUAL_MINUTES = 45  # the team's own estimate of time from filing to published summary, before the agent

# Per week: share of drafts opened, and of those, shares approved unchanged / approved after edits / rejected.
WEEKS = {1: (0.45, (0.20, 0.45, 0.35)), 2: (0.60, (0.30, 0.45, 0.25)),
         3: (0.80, (0.55, 0.35, 0.10)), 4: (0.90, (0.60, 0.33, 0.07))}


def review_log(seed: int = 13) -> list[dict]:
    rng = random.Random(seed)
    log = []
    for week, (opened, outcomes) in WEEKS.items():
        for _ in range(rng.randint(26, 32)):
            analyst = rng.choice(ANALYSTS[: 2 + week] if week < 4 else ANALYSTS)
            if rng.random() > opened:
                log.append({"week": week, "analyst": analyst, "outcome": "ignored", "minutes": MANUAL_MINUTES + rng.randint(-8, 12)})
                continue
            outcome = rng.choices(["approved_unchanged", "approved_edited", "rejected"], weights=outcomes)[0]
            minutes = {"approved_unchanged": rng.randint(4, 9), "approved_edited": rng.randint(10, 22),
                       "rejected": MANUAL_MINUTES + rng.randint(0, 15)}[outcome]
            log.append({"week": week, "analyst": analyst, "outcome": outcome, "minutes": minutes})
    return log


def main() -> None:
    log = review_log()
    print(f"{'week':<6}{'drafts':>7}{'opened':>8}{'used':>7}{'unchanged':>11}{'rejected':>10}{'analysts':>10}{'median min':>12}")
    for week in WEEKS:
        rows = [r for r in log if r["week"] == week]
        c = Counter(r["outcome"] for r in rows)
        opened = len(rows) - c["ignored"]
        used = c["approved_unchanged"] + c["approved_edited"]
        active = len({r["analyst"] for r in rows if r["outcome"] != "ignored"})
        print(f"{week:<6}{len(rows):>7}{opened / len(rows):>8.0%}{used / len(rows):>7.0%}{c['approved_unchanged'] / len(rows):>11.0%}"
              f"{c['rejected'] / len(rows):>10.0%}{f'{active} of {len(ANALYSTS)}':>10}{median(r['minutes'] for r in rows):>12.0f}")
    print(f"\nmanual baseline: about {MANUAL_MINUTES} minutes per filing (the team's estimate)")


if __name__ == "__main__":
    main()
