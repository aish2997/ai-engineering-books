"""Exercise 1: a contains scorer that accepts alternative phrasings.

A key fact may now be a string, or a list of strings of which any one will do.
With ["30 days", "30-day"] for ref-02, the false alarm on version 2 goes away.

Run from the code/ folder:  python -m ch03.solutions.ex1_any_of
"""

from ch03.helpline import helpline_v2
from ch03.run_baseline import CASES_PATH
from evalkit import Case, Score, load_cases, print_report, run_eval


def contains_any_of(case: Case, output: str) -> Score:
    missing = []
    for fact in case.metadata["key_facts"]:
        alternatives = [fact] if isinstance(fact, str) else fact
        if not any(a.lower() in output.lower() for a in alternatives):
            missing.append(fact)
    return Score("contains_any_of", 0.0 if missing else 1.0, f"missing {missing}" if missing else "")


cases = load_cases(CASES_PATH)
for case in cases:
    if case.id == "ref-02":
        case.metadata["key_facts"] = [["30 days", "30-day"]]

run = run_eval("helpline-v2", helpline_v2, cases, [contains_any_of])
print_report(run)
print("still failing:", [r.case.id for r in run.failures("contains_any_of")])
