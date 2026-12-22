"""Exercise 2: delete one rule from the V3 judge prompt and see which errors come back.

    python -m ch06.solutions.ex2_remove_a_rule
"""

from pathlib import Path

from evalkit import load_cases

from ch06.agreement import EXAMPLE_REASONS, by_kind, measure
from ch06.judge import v3_with_examples

DATA = Path(__file__).parent.parent / "data"

if __name__ == "__main__":
    cases = load_cases(DATA / "labelled_answers.jsonl")
    v3 = v3_with_examples([(c, EXAMPLE_REASONS[c.id]) for c in cases if c.id in EXAMPLE_REASONS])
    rules = [line for line in v3.splitlines() if line[:2] in ("4.", "5.", "6.")]
    table, _ = measure(v3, cases)
    print(f"all rules      agreement {table.agreement:.0%}  TPR {table.tpr:.0%}  TNR {table.tnr:.0%}")
    for rule in rules:
        table, wrong = measure(v3.replace(rule + "\n", ""), cases)
        print(f"without rule {rule[0]} agreement {table.agreement:.0%}  TPR {table.tpr:.0%}  TNR {table.tnr:.0%}   {by_kind(wrong)}")
