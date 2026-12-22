"""The release gate: compare a candidate run with the stored baseline, slice by slice.

Exit code 0 means the change may merge; 1 means it may not; 2 means the
comparison itself is invalid (for example the dataset changed under the baseline).

Run from the code/ folder:
    python -m ch12.gate smoke --prompt v2
    python -m ch12.gate smoke --prompt v2 --overall-only   # the old, average-only gate
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from evalkit import RunResult

from ch12.pr_comment import render_comment
from ch12.suite import HERE, SLICES, baseline_paths, run_suite

SCORER = "correct"
OVERALL_MIN = 0.85  # absolute threshold on the average
SLICE_MIN = 0.80  # absolute threshold on every slice
MAX_SLICE_DROP = 0.05  # tolerance: how far a slice may fall below its baseline


@dataclass
class SliceCheck:
    name: str
    baseline: float
    candidate: float
    passed: bool
    why: str = ""

    @property
    def delta(self) -> float:
        return self.candidate - self.baseline


def check_overall(baseline: RunResult, candidate: RunResult) -> SliceCheck:
    b, c = baseline.mean(SCORER), candidate.mean(SCORER)
    return SliceCheck("overall", b, c, c >= OVERALL_MIN, "" if c >= OVERALL_MIN else f"below {OVERALL_MIN:.2f}")


def check_slices(baseline: RunResult, candidate: RunResult) -> list[SliceCheck]:
    checks = []
    for tag in SLICES:
        b, c = baseline.mean(SCORER, tag), candidate.mean(SCORER, tag)
        reasons = []
        if c < SLICE_MIN:
            reasons.append(f"below {SLICE_MIN:.2f}")
        if b - c > MAX_SLICE_DROP:
            reasons.append(f"dropped more than {MAX_SLICE_DROP:.2f}")
        checks.append(SliceCheck(tag, b, c, not reasons, ", ".join(reasons)))
    return checks


def print_checks(checks: list[SliceCheck]) -> None:
    print(f"{'slice':<10}{'baseline':>9}{'candidate':>11}{'delta':>8}  result")
    for c in checks:
        result = "ok" if c.passed else f"FAIL ({c.why})"
        print(f"{c.name:<10}{c.baseline:>9.2f}{c.candidate:>11.2f}{c.delta:>+8.2f}  {result}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", choices=["smoke", "nightly"])
    parser.add_argument("--prompt", default="v1")
    parser.add_argument("--overall-only", action="store_true")
    args = parser.parse_args()

    run_path, meta_path = baseline_paths(args.suite)
    baseline = RunResult.load(run_path)
    baseline_meta = json.loads(meta_path.read_text())
    candidate, meta = run_suite(args.suite, args.prompt)

    if meta["suite_sha"] != baseline_meta["suite_sha"]:
        print("The dataset changed since the baseline was recorded. Re-record the baseline first.")
        return 2

    checks = [check_overall(baseline, candidate)]
    if not args.overall_only:
        checks += check_slices(baseline, candidate)
    errors = [r for r in candidate.results if r.error]
    passed = all(c.passed for c in checks) and not errors

    print(f"gate: {args.suite} suite, prompt {meta['prompt']} [{meta['prompt_sha']}] "
          f"against baseline {baseline_meta['prompt']} [{baseline_meta['prompt_sha']}]")
    print_checks(checks)
    if errors:
        print(f"task errors: {len(errors)}")

    out = HERE / "runs"
    out.mkdir(exist_ok=True)
    candidate.save(out / f"{candidate.name}.json")
    comment = render_comment(baseline, candidate, checks, meta, baseline_meta, passed)
    (out / f"{candidate.name}.md").write_text(comment)
    print(f"report: {(out / (candidate.name + '.md')).relative_to(HERE.parent)}")
    print("GATE PASSED" if passed else "GATE FAILED")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
