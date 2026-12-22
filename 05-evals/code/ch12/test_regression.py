"""pytest entry point for the smoke suite, so `pytest` and CI can run it like any test.

Run from the code/ folder:
    python -m pytest ch12/test_regression.py -q
    HELPLINE_PROMPT=v2 python -m pytest ch12/test_regression.py -q
"""

import os

import pytest

from evalkit import RunResult

from ch12.gate import check_slices
from ch12.suite import SLICES, baseline_paths, run_suite

PROMPT = os.environ.get("HELPLINE_PROMPT", "v1")


@pytest.fixture(scope="module")
def runs() -> tuple[RunResult, RunResult]:
    """Run the suite once for the whole module, not once per test."""
    baseline = RunResult.load(baseline_paths("smoke")[0])
    candidate, _ = run_suite("smoke", PROMPT)
    return baseline, candidate


def test_no_task_errors(runs):
    _, candidate = runs
    assert [r.case.id for r in candidate.results if r.error] == []


@pytest.mark.parametrize("slice_name", SLICES)
def test_slice_has_not_regressed(runs, slice_name):
    baseline, candidate = runs
    check = next(c for c in check_slices(baseline, candidate) if c.name == slice_name)
    failing = [r.case.id for r in candidate.failures("correct") if slice_name in r.case.tags]
    assert check.passed, (
        f"{slice_name}: {check.baseline:.2f} -> {check.candidate:.2f} ({check.why}); failing cases: {failing}"
    )
