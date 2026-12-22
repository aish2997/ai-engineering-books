"""Exercise 2: medication recall by name only, next to the strict (name, dose, frequency) recall.

    python -m ch05.solutions.ex2_name_recall
"""

from ch05.run_journa import pooled, run
from ch05.scorers import norm_text, parse_record, prf

if __name__ == "__main__":
    result = run()
    tp = fn = 0
    for r in result.results:
        record = parse_record(r.output)
        got = {norm_text(m["name"]) for m in record["medications"]} if record else set()
        want = {norm_text(m["name"]) for m in r.case.expected["medications"]}
        tp += len(want & got)
        fn += len(want - got)
    strict = prf(*pooled(result))[1]
    print(f"strict recall (name, dose, frequency): {strict:.0%}")
    print(f"name-only recall:                      {tp / (tp + fn):.0%}")
    print("The gap is the medicines that were found but recorded with the wrong dose or frequency.")
