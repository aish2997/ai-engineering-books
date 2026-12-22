"""Exercise 2: turn the attempt log into the table you would want on a dashboard.

Run from code/:  python -m ch14.solutions.ex2_log_summary
"""
from __future__ import annotations

from collections import Counter

from ch14.replay import full, replay

if __name__ == "__main__":
    service, _ = replay(full)
    buckets: dict[int, Counter] = {}
    for entry in service.log:
        buckets.setdefault(int(entry["t"] // 600), Counter())[f"{entry['model']}: {entry['result']}"] += 1
    for bucket in sorted(buckets):
        print(f"minutes {bucket * 10:02d}-{bucket * 10 + 10:02d}")
        for key, count in sorted(buckets[bucket].items()):
            print(f"   {count:>3}  {key}")
