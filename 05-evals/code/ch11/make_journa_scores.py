"""Writes data/journa_scores.jsonl: per-visit scores for 100 Journa visits.

The six visits in visits.jsonl are enough to show how each scorer works, but
too few to show rates. This file stands in for the result of running the same
three evals on a 100-visit eval set. It is generated with a fixed seed, with
the failure counts set by hand: 2 wrong visit types, 9 unfaithful summaries.

Run from the code/ folder:  python -m ch11.make_journa_scores
"""

from __future__ import annotations

import json
import random
from pathlib import Path

OUT = Path(__file__).parent / "data" / "journa_scores.jsonl"
TYPES = ["new complaint"] * 55 + ["follow-up"] * 30 + ["medication review"] * 15


def main() -> None:
    rng = random.Random(11)
    ids = list(range(1, 101))
    wrong_type = set(rng.sample(ids, 2))
    unfaithful = set(rng.sample(ids, 9))
    rows = []
    for i in ids:
        rows.append({
            "id": f"visit-{i:03d}",
            "visit_type": TYPES[i - 1],
            "type_correct": 0 if i in wrong_type else 1,
            "field_accuracy": rng.choices([1.0, 0.8, 0.6], weights=[70, 24, 6])[0],  # share of 5 fields correct
            "coverage": rng.choices([1.0, 0.75, 0.5], weights=[72, 22, 6])[0],  # share of key points covered
            "faithful": 0 if i in unfaithful else 1,
        })
    OUT.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"wrote {len(rows)} rows to {OUT.name}")


if __name__ == "__main__":
    main()
