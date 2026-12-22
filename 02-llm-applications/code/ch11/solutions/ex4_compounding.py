"""Exercise 4: how per-stage accuracy turns into end-to-end accuracy.

python -m ch11.solutions.ex4_compounding

Illustrative rates, not measurements. A medication entry is right only if the
name was transcribed correctly, the speaker was labelled correctly, and the
extraction step read it correctly. If the stages fail independently, the
chances multiply.
"""

from __future__ import annotations

STAGES = {"name transcribed correctly": 0.95, "speaker labelled correctly": 0.97, "extracted correctly": 0.96}
MEDICATIONS_PER_RECORD = 5


def main() -> None:
    per_entry = 1.0
    for stage, rate in STAGES.items():
        per_entry *= rate
        print(f"{stage:<28} {rate:.0%}   running product {per_entry:.1%}")
    per_record = per_entry**MEDICATIONS_PER_RECORD
    print(f"one medication entry fully right: {per_entry:.1%}")
    print(f"all {MEDICATIONS_PER_RECORD} entries in a record right:   {per_record:.1%}")
    print(f"records with at least one wrong entry: {1 - per_record:.0%}")
    improved = (0.99 * 0.97 * 0.96) ** MEDICATIONS_PER_RECORD
    print(f"with names at 99% (vocabulary): all {MEDICATIONS_PER_RECORD} right in {improved:.1%} of records")
    print("Three stages that each look fine leave close to half of all records needing a fix,")
    print("which is why the last stage is a person and not another model.")


if __name__ == "__main__":
    main()
