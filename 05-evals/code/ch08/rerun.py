"""Run the whole 500-case eval set before and after the truncation fix.

    python -m ch08.rerun
"""

from __future__ import annotations

from pathlib import Path

from evalkit import compare, load_cases, run_eval

from ch08.helpline import MAX_TOOL_CHARS, answer_message
from ch08.scorers import correct

DATA = Path(__file__).parent / "data"


def main() -> None:
    cases = load_cases(DATA / "cases.jsonl")
    before = run_eval("before", lambda m: answer_message(m, MAX_TOOL_CHARS), cases, [correct])
    after = run_eval("after", lambda m: answer_message(m, None), cases, [correct])
    for run in (before, after):
        passed = len(run.results) - len(run.failures("correct"))
        print(f"{run.name:<7} pass rate {passed}/{len(run.results)} = {run.mean('correct'):.1%}")
    report = compare(before, after)["correct"]
    print(f"delta   {report['delta'] * 100:+.1f} points   fixed {len(report['fixed'])}   regressed {len(report['regressed'])}")
    for tag in ("order", "policy"):
        print(f"  [{tag}] {before.mean('correct', tag):.1%} -> {after.mean('correct', tag):.1%}")


if __name__ == "__main__":
    main()
