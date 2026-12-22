"""One blended quality score versus one number per task, on 100 Journa visits.

Run from the code/ folder:  python -m ch11.journa_blend
"""

from __future__ import annotations

import json
from pathlib import Path

DATA = Path(__file__).parent / "data"
PARTS = ["type_correct", "field_accuracy", "coverage", "faithful"]
RELEASE_BAR = 0.90


def load_scores() -> list[dict]:
    lines = (DATA / "journa_scores.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def main() -> None:
    rows = load_scores()
    blended = mean([mean([row[p] for p in PARTS]) for row in rows])
    verdict = "PASS" if blended >= RELEASE_BAR else "FAIL"
    print(f"visits: {len(rows)}")
    print(f"blended quality score: {blended:.3f}   (release bar {RELEASE_BAR:.2f}: {verdict})\n")

    print("the same results, one line per task:")
    print(f"  visit type accuracy        {mean([r['type_correct'] for r in rows]):.2f}"
          f"   ({sum(1 - r['type_correct'] for r in rows)} wrong)")
    print(f"  record field-level acc.    {mean([r['field_accuracy'] for r in rows]):.2f}"
          f"   ({sum(r['field_accuracy'] < 1 for r in rows)} records with one or more wrong fields)")
    print(f"  summary key-point coverage {mean([r['coverage'] for r in rows]):.2f}"
          f"   ({sum(r['coverage'] < 1 for r in rows)} summaries missing a key point)")
    print(f"  summary faithfulness       {mean([r['faithful'] for r in rows]):.2f}"
          f"   ({sum(1 - r['faithful'] for r in rows)} summaries with an unsupported statement)")

    # How much can faithfulness fall before the blended score notices?
    worst = [dict(r, faithful=0) if i < 20 else r for i, r in enumerate(sorted(rows, key=lambda r: r["faithful"]))]
    blended_worst = mean([mean([row[p] for p in PARTS]) for row in worst])
    print(f"\nwith 20 unfaithful summaries instead of 9, the blended score is {blended_worst:.3f}")


if __name__ == "__main__":
    main()
