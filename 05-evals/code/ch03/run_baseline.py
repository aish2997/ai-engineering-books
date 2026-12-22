"""Run the Helpline eval on version 1 and save the run as the baseline.

Run from the code/ folder:  python -m ch03.run_baseline
"""

from __future__ import annotations

from pathlib import Path

from ch03.helpline import helpline_v1
from ch03.scorers import contains_key_facts, exact_match
from evalkit import RunResult, load_cases, print_report, run_eval

HERE = Path(__file__).parent
CASES_PATH = HERE / "data" / "helpline_cases.jsonl"
RUNS_DIR = HERE / "runs"


def print_failures(run: RunResult, scorer: str) -> None:
    for r in run.failures(scorer):
        print(f"[{r.case.id}] {r.case.input}")
        print(f"    output:   {r.output}")
        print(f"    expected: {r.case.expected}")
        print(f"    reason:   {r.score(scorer).reason}")


def main() -> None:
    cases = load_cases(CASES_PATH)
    run = run_eval("helpline-v1", helpline_v1, cases, [exact_match, contains_key_facts])

    print_report(run, by_tag=True)
    print("\nFailures on contains_key_facts\n")
    print_failures(run, "contains_key_facts")

    RUNS_DIR.mkdir(exist_ok=True)
    run.save(RUNS_DIR / "helpline-v1.json")
    print(f"\nSaved to {(RUNS_DIR / 'helpline-v1.json').relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
