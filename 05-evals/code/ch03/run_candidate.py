"""Run the Helpline eval on version 2 and compare it with the saved baseline.

Run `python -m ch03.run_baseline` first, then:  python -m ch03.run_candidate
"""

from __future__ import annotations

from ch03.helpline import helpline_v2
from ch03.run_baseline import CASES_PATH, RUNS_DIR, print_failures
from ch03.scorers import contains_key_facts, exact_match
from evalkit import RunResult, compare, load_cases, print_report, run_eval


def main() -> None:
    baseline_path = RUNS_DIR / "helpline-v1.json"
    if not baseline_path.exists():
        raise SystemExit("No baseline yet. Run `python -m ch03.run_baseline` first.")
    baseline = RunResult.load(baseline_path)

    cases = load_cases(CASES_PATH)
    candidate = run_eval("helpline-v2", helpline_v2, cases, [exact_match, contains_key_facts])
    print_report(candidate, by_tag=True)
    candidate.save(RUNS_DIR / "helpline-v2.json")

    print("\nCompared with helpline-v1\n")
    for scorer, diff in compare(baseline, candidate).items():
        print(f"{scorer}: {diff['baseline']:.2f} -> {diff['candidate']:.2f}  ({diff['delta']:+.2f})")
        print(f"  fixed     ({len(diff['fixed'])}): {', '.join(diff['fixed']) or '-'}")
        print(f"  regressed ({len(diff['regressed'])}): {', '.join(diff['regressed']) or '-'}")

    print("\nStill failing on contains_key_facts\n")
    print_failures(candidate, "contains_key_facts")


if __name__ == "__main__":
    main()
