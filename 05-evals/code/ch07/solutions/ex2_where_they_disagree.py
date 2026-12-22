"""Exercise 2: round-1 agreement broken down by the kind of answer.

    python -m ch07.solutions.ex2_where_they_disagree
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from ch07.agreement import labels_by_reviewer, load_jsonl

DATA = Path(__file__).parent.parent / "data"
OMISSION_WORDS = ("leaves out", "misses", "doesn't mention", "incomplete", "only covers", "omits", "nothing about")


def main() -> None:
    final = {r["answer_id"]: r for r in load_jsonl(DATA / "adjudicated.jsonl")}
    for round_no in (1, 2):
        rows = load_jsonl(DATA / f"labels_round{round_no}.jsonl")
        by = labels_by_reviewer(rows)
        groups: dict[str, list[bool]] = defaultdict(list)
        for aid, f in final.items():
            groups[f["category"] or "passed by adjudication"].append(by["priya"][aid] == by["daniel"][aid])
        print(f"Round {round_no}: agreement by final category")
        for category, agreed in sorted(groups.items(), key=lambda kv: sum(kv[1]) / len(kv[1])):
            print(f"  {category:<24}{sum(agreed):>3}/{len(agreed):<3} {sum(agreed) / len(agreed):.0%}")

        notes: dict[str, list[str]] = defaultdict(list)
        for r in rows:
            notes[r["answer_id"]].append(r["note"].lower())
        split = [aid for aid in final if by["priya"][aid] != by["daniel"][aid]]
        about_omission = [aid for aid in split if any(w in n for n in notes[aid] for w in OMISSION_WORDS)]
        print(f"  disagreements whose notes mention an omission: {len(about_omission)}/{len(split)}\n")


if __name__ == "__main__":
    main()
