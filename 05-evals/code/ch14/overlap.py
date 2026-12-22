"""Check a test set for overlap with the training set: exact and near-duplicate.

Run with `python -m ch14.overlap`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from evalkit import Case, load_cases, run_eval

from .models import FINETUNE, make_task
from .scorers import med_recall

DATA = Path(__file__).parent / "data"


def normalise(text: str) -> str:
    """Lowercase, drop punctuation (keeping decimals such as 2.5), collapse whitespace."""
    return " ".join(re.findall(r"[a-z0-9áéíóúñ]+(?:\.[0-9]+)?", text.lower()))


def shingles(text: str, k: int = 3) -> set[tuple[str, ...]]:
    """Every run of k consecutive words. Similar texts share most of them."""
    words = normalise(text).split()
    return {tuple(words[i:i + k]) for i in range(len(words) - k + 1)}


def jaccard(a: set, b: set) -> float:
    """Shared items divided by all items: 1.0 identical, 0.0 nothing in common."""
    return len(a & b) / len(a | b) if a or b else 1.0


@dataclass
class Overlap:
    test_id: str
    train_id: str
    kind: str          # "exact" or "near"
    similarity: float


def find_overlap(train: list[Case], test: list[Case], threshold: float = 0.8) -> list[Overlap]:
    """For each test case, report its closest training case if it is too close."""
    exact = {normalise(c.input): c.id for c in train}
    train_shingles = [(c.id, shingles(c.input)) for c in train]
    found = []
    for case in test:
        if (train_id := exact.get(normalise(case.input))) is not None:
            found.append(Overlap(case.id, train_id, "exact", 1.0))
            continue
        mine = shingles(case.input)
        train_id, similarity = max(((tid, jaccard(mine, s)) for tid, s in train_shingles), key=lambda p: p[1])
        if similarity >= threshold:
            found.append(Overlap(case.id, train_id, "near", similarity))
    return found


def closest(train: list[Case], test: list[Case]) -> list[float]:
    """Similarity of each test case to its nearest training case, for choosing a threshold."""
    train_shingles = [shingles(c.input) for c in train]
    return sorted(max(jaccard(shingles(c.input), s) for s in train_shingles) for c in test)


def main() -> None:
    train = load_cases(DATA / "train.jsonl")
    first_split = load_cases(DATA / "test_first_split.jsonl")
    clean = [c for c in load_cases(DATA / "test.jsonl") if "in-distribution" in c.tags]

    leaks = find_overlap(train, first_split)
    print(f"First split: {len(first_split)} test cases against {len(train)} training cases")
    print(f"  exact duplicates: {sum(o.kind == 'exact' for o in leaks)}")
    print(f"  near duplicates:  {sum(o.kind == 'near' for o in leaks)}")
    for o in leaks[:4]:
        print(f"    {o.test_id} ~ {o.train_id}  {o.kind:<5} similarity {o.similarity:.2f}")

    leaked_ids = {o.test_id for o in leaks}
    task = make_task(FINETUNE)
    leaked = run_eval("leaked", task, [c for c in first_split if c.id in leaked_ids], [med_recall])
    rest = run_eval("rest", task, [c for c in first_split if c.id not in leaked_ids], [med_recall])
    whole = run_eval("first split", task, first_split, [med_recall])
    print("\nFine-tuned model, medication recall")
    print(f"  the {len(leaked.results)} leaked cases:        {leaked.mean('med_recall'):.3f}")
    print(f"  the other {len(rest.results)} cases:        {rest.mean('med_recall'):.3f}")
    print(f"  first split as reported:    {whole.mean('med_recall'):.3f}")

    print(f"\nClean test set: {len(find_overlap(train, clean))} overlaps")
    nearest = closest(train, clean)
    print(f"  nearest-training-case similarity: median {nearest[len(nearest) // 2]:.2f}, max {nearest[-1]:.2f}")


if __name__ == "__main__":
    main()
