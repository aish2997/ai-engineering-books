"""Journa's eval as a pytest suite.

    python -m pytest ch05/test_journa_eval.py -q

Two kinds of test live here. Hard rules are asserted once per case, so a
failure names the visit. Quality metrics are asserted once per run against a
threshold, because no system gets every case right.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from evalkit import Case, RunResult, load_cases, run_eval

from .journa import journa
from .run_journa import pooled
from .scorers import ALL_SCORERS, prf

CASES = load_cases(Path(__file__).parent / "data" / "journa_cases.jsonl")


@pytest.fixture(scope="session")
def run() -> RunResult:
    """Call the model once per case for the whole session, not once per test."""
    return run_eval("journa-pytest", journa, CASES, ALL_SCORERS)


def result_for(run: RunResult, case: Case):
    return next(r for r in run.results if r.case.id == case.id)


# ---- per-case assertions: rules with no acceptable failure rate ------------


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_record_fits_schema(run: RunResult, case: Case) -> None:
    score = result_for(run, case).score("schema_valid")
    assert score.passed, score.reason


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_no_invented_medication(run: RunResult, case: Case) -> None:
    score = result_for(run, case).score("no_invented_meds")
    assert score.passed, score.reason


# ---- aggregate assertions: quality measured over the whole set -------------


def test_medication_recall_at_least_90_percent(run: RunResult) -> None:
    tp, fp, fn = pooled(run)
    recall = prf(tp, fp, fn)[1]
    assert recall >= 0.90, f"medication recall {recall:.0%} ({fn} of {tp + fn} medications missed)"


def test_medication_precision_at_least_85_percent(run: RunResult) -> None:
    tp, fp, fn = pooled(run)
    precision = prf(tp, fp, fn)[0]
    assert precision >= 0.85, f"medication precision {precision:.0%}"


@pytest.mark.parametrize("tag,minimum", [("no_meds", 0.9), ("one_med", 0.8), ("existing_meds", 0.8)])
def test_recall_by_slice(run: RunResult, tag: str, minimum: float) -> None:
    recall = run.mean("med_recall", tag)
    assert recall >= minimum, f"mean medication recall on [{tag}] is {recall:.2f}"
