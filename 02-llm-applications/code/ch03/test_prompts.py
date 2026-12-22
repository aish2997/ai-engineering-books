"""Tests that run in CI whenever a prompt file or labels.json changes.

    python -m pytest ch03 -q
"""

import pytest

from .diff_versions import diff
from .run_versions import results_for
from .templates import get_prompt, load

# q10 needs an order lookup, which no prompt can supply (chapter 5 adds it).
KNOWN_FAILURES = {"q10"}


def test_render_rejects_a_missing_variable():
    with pytest.raises(ValueError, match="missing"):
        load("refund", 2).render(question="How long does a refund take?")


def test_production_prompt_meets_the_bar():
    production = get_prompt("refund", label="production")
    results = results_for(production.version)
    assert sum(r.passed for r in results) >= 8


def test_staging_breaks_nothing_that_production_passes():
    production = get_prompt("refund", label="production")
    staging = get_prompt("refund", label="staging")
    _, broke = diff(production.version, staging.version)
    assert broke == []


def test_staging_fails_only_the_known_cases():
    staging = get_prompt("refund", label="staging")
    failing = {r.case.id for r in results_for(staging.version) if not r.passed}
    assert failing <= KNOWN_FAILURES
