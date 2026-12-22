"""Raw agreement and Cohen's kappa between two reviewers, from scratch.

    python -m ch07.agreement
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

DATA = Path(__file__).parent / "data"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def labels_by_reviewer(rows: list[dict]) -> dict[str, dict[str, str]]:
    """{reviewer: {answer_id: label}}"""
    out: dict[str, dict[str, str]] = {}
    for row in rows:
        out.setdefault(row["reviewer"], {})[row["answer_id"]] = row["label"]
    return out


def paired(a: dict[str, str], b: dict[str, str]) -> list[tuple[str, str]]:
    """Label pairs for the items both reviewers labelled."""
    return [(a[i], b[i]) for i in sorted(a.keys() & b.keys())]


def raw_agreement(pairs: list[tuple[str, str]]) -> float:
    return sum(x == y for x, y in pairs) / len(pairs)


def chance_agreement(pairs: list[tuple[str, str]]) -> float:
    """How often two reviewers with these pass/fail habits would agree by luck."""
    n = len(pairs)
    first, second = Counter(x for x, _ in pairs), Counter(y for _, y in pairs)
    return sum((first[label] / n) * (second[label] / n) for label in first.keys() | second.keys())


def cohens_kappa(pairs: list[tuple[str, str]]) -> float:
    observed, chance = raw_agreement(pairs), chance_agreement(pairs)
    if chance == 1.0:  # both reviewers used one label for everything
        return 1.0
    return (observed - chance) / (1 - chance)


def print_table(pairs: list[tuple[str, str]], row_name: str, col_name: str) -> None:
    counts = Counter(pairs)
    print(f"{'':<16}{col_name + ' pass':>14}{col_name + ' fail':>14}{'total':>8}")
    for x in ("pass", "fail"):
        row = [counts[(x, "pass")], counts[(x, "fail")]]
        print(f"{row_name + ' ' + x:<16}{row[0]:>14}{row[1]:>14}{sum(row):>8}")
    cols = [counts[("pass", "pass")] + counts[("fail", "pass")], counts[("pass", "fail")] + counts[("fail", "fail")]]
    print(f"{'total':<16}{cols[0]:>14}{cols[1]:>14}{len(pairs):>8}")


def main() -> None:
    for round_no in (1, 2):
        by = labels_by_reviewer(load_jsonl(DATA / f"labels_round{round_no}.jsonl"))
        pairs = paired(by["priya"], by["daniel"])
        print(f"Round {round_no}")
        print_table(pairs, "priya", "daniel")
        print(f"raw agreement     {raw_agreement(pairs):.3f}")
        print(f"chance agreement  {chance_agreement(pairs):.3f}")
        print(f"Cohen's kappa     {cohens_kappa(pairs):.2f}\n")


if __name__ == "__main__":
    main()
