"""Exercise 1: a code scorer that checks the answer cites every expected clause.

    python -m ch16.solutions.ex1_cites_expected
"""

from evalkit import Case, Score

from ..scorers import is_refusal, quotes
from ..suite import ALL_SCORERS, evaluate


def cites_expected(case: Case, out: dict) -> Score:
    if is_refusal(out["text"]) or not case.expected["clauses"]:
        return Score("cites_expected", 1.0, "n/a")
    cited = {cid for _, cites in quotes(out["text"]) for cid in cites}
    missing = [c for c in case.expected["clauses"] if c not in cited]
    return Score("cites_expected", 0.0 if missing else 1.0, f"does not cite {missing}" if missing else "")


if __name__ == "__main__":
    run = evaluate("v3", scorers=[*ALL_SCORERS, cites_expected])
    print("lexa-v3, multi_clause cases on the dev split")
    print(f"  {'case':<5} {'judge':<6} {'cites_expected':<15} reason")
    for r in run.results:
        if "multi_clause" in r.case.tags:
            judge, code = r.score("legal_correct"), r.score("cites_expected")
            print(f"  {r.case.id:<5} {'pass' if judge.passed else 'FAIL':<6} {'pass' if code.passed else 'FAIL':<15} {code.reason}")
