"""A simple drift check: compare each day's online scores with a reference week.

Run from the code/ folder:  python -m ch13.drift
"""

from __future__ import annotations

import re

from ch13.online_scoring import score_sample
from ch13.simulate import generate

REFERENCE_DAYS = 7
SAMPLE_RATE = 0.20
MAX_DROP = 0.06  # alert when a day's score is this far below the reference mean
WATCHED = ["answers_question", "numbers_grounded"]


def company_of(question: str) -> str:
    match = re.search(r"(?:was|did) (.+?)'s", question)
    return match.group(1) if match else "?"


def main() -> None:
    # One pipeline for everyone, and something changes in the world on day 10.
    log = generate(days=14, seed=11, experiment=None, drift_from_day=10)
    run = score_sample(log, rate=SAMPLE_RATE, name="drift")
    days = sorted({t["day"] for t in log})

    daily = {d: {s: run.mean(s, f"day-{d:02d}") for s in WATCHED} for d in days}
    reference = {s: sum(daily[d][s] for d in days[:REFERENCE_DAYS]) / REFERENCE_DAYS for s in WATCHED}
    seen = {company_of(t["question"]) for t in log if t["day"] <= REFERENCE_DAYS}

    print(f"reference (days 1-{REFERENCE_DAYS}): " + "  ".join(f"{s} {reference[s]:.2f}" for s in WATCHED))
    print(f"\n{'day':<5}{'scored':>7}{'answers_question':>18}{'numbers_grounded':>18}{'new-company share':>19}  alert")
    for d in days:
        today = [t for t in log if t["day"] == d]
        scored = sum(f"day-{d:02d}" in r.case.tags for r in run.results)
        unseen = sum(company_of(t["question"]) not in seen for t in today) / len(today)
        dropped = [s for s in WATCHED if reference[s] - daily[d][s] > MAX_DROP]
        alert = "ALERT: " + ", ".join(dropped) if dropped and d > REFERENCE_DAYS else ""
        print(f"{d:<5}{scored:>7}{daily[d]['answers_question']:>18.2f}{daily[d]['numbers_grounded']:>18.2f}{unseen:>19.0%}  {alert}")


if __name__ == "__main__":
    main()
