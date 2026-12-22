"""Trace the fine-tuned model's failures back to the training data.

Run with `python -m ch14.trace_training`.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from evalkit import Case, load_cases, run_eval

from .models import FINETUNE, make_task
from .scorers import med_recall

DATA = Path(__file__).parent / "data"
REVISED_TO = re.compile(r"(?:make that|let's go with) (\d+(?:\.\d+)? (?:mg|mcg|ml))")


def drug_counts(train: list[Case]) -> Counter:
    """How many training records mention each drug."""
    return Counter(m["name"] for c in train for m in c.expected["medications"])


def missed_drugs(failures: list) -> Counter:
    """Drugs in the reference that the model's output did not contain at all."""
    missed: Counter = Counter()
    for r in failures:
        got = {m["name"] for m in r.output["medications"] or []}
        missed.update(m["name"] for m in r.case.expected["medications"] if m["name"] not in got)
    return missed


def revision_label_audit(train: list[Case]) -> tuple[int, int]:
    """Among training rows where the doctor revises a dose: how many labels miss the final dose?"""
    revised = wrong = 0
    for case in train:
        final_doses = REVISED_TO.findall(case.input)
        if final_doses:
            revised += 1
            labelled = {m["dose"] for m in case.expected["medications"]}
            wrong += any(dose not in labelled for dose in final_doses)
    return revised, wrong


def main() -> None:
    train = load_cases(DATA / "train.jsonl")
    test = load_cases(DATA / "test.jsonl")
    run = run_eval("ft", make_task(FINETUNE), test, [med_recall])
    failures = run.failures("med_recall")
    print(f"journa-ft-small: {len(failures)} of {len(test)} test cases miss at least one medication\n")

    counts = drug_counts(train)
    print("Drugs the model failed to output, and how often each appears in the training records:")
    for name, n in missed_drugs([f for f in failures if "spanish" not in f.case.tags]).most_common(8):
        print(f"  {name:<20} missed {n:>2} times   training records: {counts[name]}")

    wrong_dose = [f for f in failures if "in-distribution" in f.case.tags]
    with_revision = sum("revised-dose" in f.case.metadata["traits"] for f in wrong_dose)
    print(f"\nIn-distribution failures: {len(wrong_dose)}, of which the doctor revised a dose in {with_revision}")
    revised, wrong = revision_label_audit(train)
    print(f"Training rows where the doctor revises a dose: {revised}")
    print(f"  label holds the dose the doctor replaced:    {wrong} ({wrong / revised:.0%})")

    print(f"\nTraining rows by language: {dict(Counter(c.metadata['language'] for c in train))}")
    print(f"Training rows by department: {dict(Counter(c.metadata['department'] for c in train))}")


if __name__ == "__main__":
    main()
