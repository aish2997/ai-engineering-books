"""List the answers two reviewers labelled differently, with both notes.

    python -m ch07.disagreements             # round 1
    python -m ch07.disagreements --round 2   # the adjudication worksheet
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from ch07.agreement import load_jsonl

DATA = Path(__file__).parent / "data"


def disagreements(rows: list[dict]) -> list[dict]:
    """One record per answer where the two labels differ."""
    by_answer: dict[str, dict[str, dict]] = {}
    for row in rows:
        by_answer.setdefault(row["answer_id"], {})[row["reviewer"]] = row
    return [
        {"answer_id": aid, **{name: r for name, r in pair.items()}}
        for aid, pair in sorted(by_answer.items())
        if len({r["label"] for r in pair.values()}) > 1
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", type=int, default=1, choices=[1, 2])
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()

    answers = {a["id"]: a for a in load_jsonl(DATA / "answers.jsonl")}
    rows = load_jsonl(DATA / f"labels_round{args.round}.jsonl")
    found = disagreements(rows)
    print(f"Round {args.round}: {len(found)} disagreements out of {len(rows) // 2} answers")

    direction = Counter(f"priya {d['priya']['label']} / daniel {d['daniel']['label']}" for d in found)
    for key, n in direction.most_common():
        print(f"  {key}: {n}")
    by_clause = Counter(answers[d["answer_id"]]["clause_type"] for d in found)
    print("  by clause type: " + ", ".join(f"{k} {n}" for k, n in by_clause.most_common()))
    print()
    for d in found[: args.limit]:
        a = answers[d["answer_id"]]
        print(f"{d['answer_id']}  {a['clause_type']}  ({a['governing_law']})")
        for name in ("priya", "daniel"):
            print(f"    {name:<7}{d[name]['label']:<5} {d[name]['note'] or '-'}")


if __name__ == "__main__":
    main()
