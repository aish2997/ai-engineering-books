"""How the near-duplicate threshold changes what survives.

    python -m ch04.thresholds
"""

from __future__ import annotations

import json
from pathlib import Path

from evalkit import Case

from .coverage import dedupe
from .scrub import scrub

DATA = Path(__file__).parent / "data"

if __name__ == "__main__":
    tickets = [json.loads(line) for line in (DATA / "support_logs.jsonl").read_text().splitlines()]
    cases = [Case(t["ticket_id"], scrub(t["message"])[0], metadata={"n": len(t["categories"])}) for t in tickets]
    by_id = {c.id: c for c in cases}
    print(f"{len(cases)} tickets, {sum(c.metadata['n'] > 1 for c in cases)} with two questions")
    print(f"  {'threshold':<10}{'kept':>5}{'two-question kept':>19}{'two-question merged into one-question':>38}")
    for threshold in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        kept, dropped = dedupe(cases, threshold)
        multi_kept = sum(c.metadata["n"] > 1 for c in kept)
        bad = [(a, b) for a, b in dropped if by_id[a].metadata["n"] > by_id[b].metadata["n"]]
        print(f"  {threshold:<10}{len(kept):>5}{multi_kept:>19}{len(bad):>38}")
    _, dropped = dedupe(cases, 0.8)
    a, b = dropped[8]
    print(f"\nA pair merged at 0.8:\n  {by_id[a].input}\n  {by_id[b].input}")
