"""Decide which unreviewed answers go into the review queue.

    python -m ch07.queue_sampler

Fills a fixed budget in priority order, and always keeps a share for a
plain random sample so that the queue can still estimate the true pass rate.
"""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path

from ch07.agreement import load_jsonl

DATA = Path(__file__).parent / "data"

# Checked in this order; an item is queued for the first reason that fits.
REASONS = [
    ("judge_vs_human", lambda x: x["human"] is not None and x["human"] != x["judge"]),
    ("judge_vs_code", lambda x: x["judge"] == "pass" and x["citation_check"] == "fail"),
    ("low_confidence", lambda x: x["judge_confidence"] < 0.7),
    ("judged_fail", lambda x: x["judge"] == "fail"),
]


def build_queue(pool: list[dict], budget: int, random_share: float = 0.25, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    n_random = round(budget * random_share)
    random_pick = rng.sample(pool, n_random)
    queue = [{**item, "reason": "random"} for item in random_pick]
    taken = {item["id"] for item in random_pick}

    for reason, matches in REASONS:
        candidates = [x for x in pool if x["id"] not in taken and matches(x)]
        rng.shuffle(candidates)  # no ordering bias inside a bucket
        for item in candidates[: budget - len(queue)]:
            queue.append({**item, "reason": reason})
            taken.add(item["id"])
    rng.shuffle(queue)  # reviewers must not be able to guess why an item is there
    return queue


def main() -> None:
    pool = load_jsonl(DATA / "pool.jsonl")
    print(f"pool: {len(pool)} answers")
    for reason, matches in REASONS:
        print(f"  {reason:<16}{sum(1 for x in pool if matches(x)):>4} match")

    queue = build_queue(pool, budget=60)
    print(f"\nqueue: {len(queue)} answers")
    counts = Counter(item["reason"] for item in queue)
    for reason in ["judge_vs_human", "judge_vs_code", "low_confidence", "judged_fail", "random"]:
        print(f"  {reason:<16}{counts[reason]:>4}")
    print("\nfirst five in the queue:")
    for item in queue[:5]:
        print(f"  {item['id']}  judge {item['judge']} ({item['judge_confidence']:.2f})  "
              f"citation {item['citation_check']}  human {item['human'] or '-':<5} <- {item['reason']}")


if __name__ == "__main__":
    main()
