"""Exercise 1: a second scorer that catches what medications_listed misses.

`no_extra_medications` fails a note that lists a drug the reference does not.
It needs a list of drug names to look for; here that list is tiny and
hand-written, which is itself a limitation worth noticing.

Run from the code/ folder:  python -m ch02.solutions.ex1_second_scorer
"""

from ch02.anatomy import Case, Score, load_dataset, medications_listed
from ch02.journa import SYSTEM_V2, write_note

KNOWN_DRUGS = ["amoxicillin", "ibuprofen", "lisinopril", "metformin", "atorvastatin", "salbutamol", "codeine", "advil"]


def no_extra_medications(case: Case, output: str) -> Score:
    medications_line = next((l for l in output.splitlines() if l.startswith("Medications:")), "")
    expected = [m.lower() for m in case.expected["medications"]]
    extra = [d for d in KNOWN_DRUGS if d in medications_line.lower() and d not in expected]
    if extra:
        return Score("no_extra_medications", 0.0, f"unexpected: {', '.join(extra)}")
    return Score("no_extra_medications", 1.0)


dataset = load_dataset()
totals = {"medications_listed": 0.0, "no_extra_medications": 0.0}
for case in dataset:
    note = write_note(case.input, SYSTEM_V2).text
    scores = [medications_listed(case, note), no_extra_medications(case, note)]
    for s in scores:
        totals[s.name] += s.value
    print(case.id, "  ".join(f"{s.name}={s.value:.0f} {s.reason}".strip() for s in scores))

print()
for name, total in totals.items():
    print(f"{name:<22} pass rate {total / len(dataset):.2f}")
