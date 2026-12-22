"""Count the failure modes and rank them by frequency x severity.

    python -m ch08.prioritise

Reads data/coded.jsonl (written by group_notes) and data/taxonomy.json.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

DATA = Path(__file__).parent / "data"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def priority_table(coded: list[dict], taxonomy: list[dict]) -> list[dict]:
    counts = Counter(c["mode"] for c in coded)
    total = sum(counts.values())
    rows = [
        {
            **mode,
            "count": counts[mode["id"]],
            "share": counts[mode["id"]] / total,
            "priority": counts[mode["id"]] * mode["severity"],
        }
        for mode in taxonomy
    ]
    return sorted(rows, key=lambda r: -r["priority"])


def main() -> None:
    coded = load_jsonl(DATA / "coded.jsonl")
    taxonomy = json.loads((DATA / "taxonomy.json").read_text())
    rows = priority_table(coded, taxonomy)

    print(f"{'failure mode':<26}{'count':>5}{'share':>7}{'sev':>5}{'count x sev':>13}   root cause")
    for r in rows:
        print(f"{r['name']:<26}{r['count']:>5}{r['share']:>7.0%}{r['severity']:>5}{r['priority']:>13}   {r['root_cause']}")
    print(f"{'total':<26}{sum(r['count'] for r in rows):>5}")

    print("\nFailures by root cause:")
    by_cause = Counter()
    for r in rows:
        by_cause[r["root_cause"]] += r["count"]
    for cause, n in by_cause.most_common():
        print(f"  {cause:<10}{n:>3}  {n / len(coded):.0%}")


if __name__ == "__main__":
    main()
