"""Exercise 2: what happens if you split before removing near-duplicates.

    python -m ch04.solutions.ex2_leak
"""

import json
from pathlib import Path

from ch04.build import case_from_ticket
from ch04.coverage import dedupe
from ch04.split import leaks, split_cases

DATA = Path(__file__).parent.parent / "data"

if __name__ == "__main__":
    tickets = [json.loads(line) for line in (DATA / "support_logs.jsonl").read_text().splitlines()]
    raw = [case_from_ticket(t) for t in tickets]

    dev, heldout = split_cases(raw)
    leaked = {h for _, h in leaks(dev, heldout)}
    print(f"split first:  {len(heldout)} held-out cases, {len(leaked)} have a near-twin in dev ({len(leaked) / len(heldout):.0%})")

    unique, _ = dedupe(raw)
    dev, heldout = split_cases(unique)
    leaked = {h for _, h in leaks(dev, heldout)}
    print(f"dedupe first: {len(heldout)} held-out cases, {len(leaked)} have a near-twin in dev")
