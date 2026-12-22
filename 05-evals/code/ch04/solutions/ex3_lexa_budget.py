"""Exercise 3: choose which Lexa questions to send to the lawyers on a fixed budget.

Candidates carry a contract type and a risk level. We can afford 40
reference answers. Spend them so that every contract type is covered and
high-risk questions get most of the budget.

    python -m ch04.solutions.ex3_lexa_budget
"""

import itertools
import random
from collections import Counter

CONTRACT_TYPES = ["nda", "employment", "lease", "supplier", "licence"]
BUDGET = 40
WEIGHT = {"high": 3, "medium": 2, "low": 1}


def candidates(seed: int = 3) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for n in range(240):
        # Traffic is lopsided: most questions are low-risk NDA lookups.
        rows.append(
            {
                "id": f"q{n:03d}",
                "contract": rng.choices(CONTRACT_TYPES, [45, 25, 15, 10, 5])[0],
                "risk": rng.choices(["low", "medium", "high"], [70, 22, 8])[0],
            }
        )
    return rows


def choose(rows: list[dict], budget: int, seed: int = 3) -> list[dict]:
    """Round-robin over (contract, risk) cells, visiting high-risk cells more often."""
    rng = random.Random(seed)
    cells: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        cells.setdefault((row["contract"], row["risk"]), []).append(row)
    for members in cells.values():
        rng.shuffle(members)
    order = [cell for cell in sorted(cells) for _ in range(WEIGHT[cell[1]])]
    chosen: list[dict] = []
    for cell in itertools.cycle(order):
        if len(chosen) == budget or not any(cells.values()):
            break
        if cells[cell]:
            chosen.append(cells[cell].pop())
    return chosen


if __name__ == "__main__":
    rows = candidates()
    picked = choose(rows, BUDGET)
    naive = random.Random(3).sample(rows, BUDGET)
    for name, sample in (("all candidates", rows), ("random 40", naive), ("stratified 40", picked)):
        risk = Counter(r["risk"] for r in sample)
        contract = Counter(r["contract"] for r in sample)
        print(f"{name:<15} risk {dict(sorted(risk.items()))}  contracts {dict(sorted(contract.items()))}")
