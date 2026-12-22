"""Exercise 2: a scorer for things the reply must never say.

Run from the code/ folder:  python -m ch03.solutions.ex2_forbidden
"""

from ch03.helpline import helpline_v1, helpline_v2
from ch03.run_baseline import CASES_PATH
from evalkit import Case, Score, load_cases, run_eval

# Claims that contradict the shop's policy, whatever the question was.
FORBIDDEN = ["14 days", "worldwide", "same-day", "store credit only"]


def no_forbidden_claims(case: Case, output: str) -> Score:
    found = [p for p in FORBIDDEN if p.lower() in output.lower()]
    return Score("no_forbidden_claims", 0.0 if found else 1.0, f"said {found}" if found else "")


cases = load_cases(CASES_PATH)
for name, task in [("helpline-v1", helpline_v1), ("helpline-v2", helpline_v2)]:
    run = run_eval(name, task, cases, [no_forbidden_claims])
    print(f"{name}: mean {run.mean('no_forbidden_claims'):.2f}")
    for r in run.failures("no_forbidden_claims"):
        print(f"  [{r.case.id}] {r.score('no_forbidden_claims').reason}")
