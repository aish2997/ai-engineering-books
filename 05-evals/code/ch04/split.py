"""Split a dataset into a dev set and a held-out set, reproducibly.

    python -m ch04.split
"""

from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path

from evalkit import Case, load_cases, save_cases

from .coverage import similarity, tag_counts

DATA = Path(__file__).parent / "data"


def stratum(case: Case) -> str:
    """Group cases so each group is split in the same proportion."""
    feature = next((t for t in ("multi_intent", "vague") if t in case.tags), "plain")
    return f"{case.tags[0]}/{feature}"


def split_cases(cases: list[Case], heldout_fraction: float = 0.3, seed: int = 7) -> tuple[list[Case], list[Case]]:
    """A stratified split: the same seed always gives the same two sets."""
    groups: dict[str, list[Case]] = defaultdict(list)
    for case in sorted(cases, key=lambda c: c.id):  # sort so file order cannot change the split
        groups[stratum(case)].append(case)
    rng = random.Random(seed)
    dev: list[Case] = []
    heldout: list[Case] = []
    for name in sorted(groups):
        members = groups[name]
        rng.shuffle(members)
        cut = round(len(members) * heldout_fraction)
        heldout += members[:cut]
        dev += members[cut:]
    return dev, heldout


def leaks(dev: list[Case], heldout: list[Case], threshold: float = 0.8) -> list[tuple[str, str]]:
    """Pairs of near-identical inputs that sit on opposite sides of the split."""
    return [(d.id, h.id) for h in heldout for d in dev if similarity(d.input, h.input) >= threshold]


if __name__ == "__main__":
    cases = load_cases(DATA / "helpline_v2.jsonl")
    dev, heldout = split_cases(cases)
    save_cases(dev, DATA / "helpline_v2_dev.jsonl")
    save_cases(heldout, DATA / "helpline_v2_heldout.jsonl")
    print(f"{len(cases)} cases -> dev {len(dev)}, held-out {len(heldout)}  (seed 7)")
    d, h = tag_counts(dev), tag_counts(heldout)
    print(f"  {'tag':<13}{'dev':>5}{'held-out':>10}")
    for tag in ["orders", "refunds", "shipping", "warranty", "out_of_scope", "multi_intent", "vague"]:
        print(f"  {tag:<13}{d[tag]:>5}{h[tag]:>10}")
    print(f"  near-duplicate pairs across the split: {len(leaks(dev, heldout))}")

    again_dev, _ = split_cases(cases)
    print(f"  same split on a second call: {[c.id for c in again_dev] == [c.id for c in dev]}")
