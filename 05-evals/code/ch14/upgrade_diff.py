"""Model-upgrade eval: the provider ships a new version of the frontier model.

Run with `python -m ch14.upgrade_diff`.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from evalkit import RunResult, compare, load_cases

from .compare_models import run_model
from .models import DETAILED_PROMPT, FRONTIER, FRONTIER_V2

DATA = Path(__file__).parent / "data"
SLICES = ["general-practice", "cardiology", "paediatrics", "nephrology", "rheumatology", "spanish"]
SCORERS = ["med_recall", "med_precision", "note_correct"]
MAX_SLICE_DROP = 0.02

# One added line, written after reading the regressed cases.
V2_PROMPT = DETAILED_PROMPT.replace(
    "Use the generic drug name.",
    "Use the generic drug name.\nDo not include medications that were stopped or refused, in any language.",
)


def slice_drops(old: RunResult, new: RunResult) -> list[tuple[str, str, float, float]]:
    """Every (slice, scorer) where the new model is worse by more than the allowed drop."""
    drops = []
    for tag in SLICES:
        for scorer in SCORERS:
            before, after = old.mean(scorer, tag), new.mean(scorer, tag)
            if after < before - MAX_SLICE_DROP:
                drops.append((tag, scorer, before, after))
    return drops


def report(old: RunResult, new: RunResult) -> bool:
    diff = compare(old, new)
    print(f"{'scorer':<16}{old.name:>20}{new.name:>20}{'delta':>8}{'fixed':>7}{'regressed':>11}")
    for scorer in SCORERS:
        d = diff[scorer]
        print(f"{scorer:<16}{d['baseline']:>20.3f}{d['candidate']:>20.3f}{d['delta']:>+8.3f}"
              f"{len(d['fixed']):>7}{len(d['regressed']):>11}")
    by_id = {r.case.id: r for r in new.results}
    where = Counter(by_id[i].case.tags[0] for i in diff["note_correct"]["regressed"])
    print(f"regressed cases by slice (note_correct): {dict(where)}")
    drops = slice_drops(old, new)
    for tag, scorer, before, after in drops:
        print(f"  SLICE DROP  {tag:<18}{scorer:<15}{before:.2f} -> {after:.2f}")
    print("gate:", "FAIL" if drops else "PASS")
    return not drops


def main() -> None:
    cases = load_cases(DATA / "test.jsonl")
    old = run_model(FRONTIER, cases)

    print("== Same prompt, new model version ==")
    new = run_model(FRONTIER_V2, cases)
    report(old, new)

    regressed = compare(old, new)["note_correct"]["regressed"]
    example = next(r for r in new.results if r.case.id == regressed[0])
    print(f"\nOne regressed case, {example.case.id}:")
    print("  " + example.case.input.splitlines()[3])
    print(f"  expected: {[(m['name'], m['dose']) for m in example.case.expected['medications']]}")
    print(f"  got:      {[(m['name'], m['dose']) for m in example.output['medications']]}")

    print("\n== New model version, prompt adapted ==")
    adapted = run_model(FRONTIER_V2, cases, system=V2_PROMPT)
    adapted.name = "v2 + new prompt"
    report(old, adapted)


if __name__ == "__main__":
    main()
