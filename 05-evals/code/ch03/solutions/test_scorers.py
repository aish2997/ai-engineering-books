"""Exercise 4: unit tests for the scorers. A scorer is ordinary code; test it.

Run from the code/ folder:  python -m pytest ch03/solutions/test_scorers.py -q
"""

from ch03.scorers import contains_key_facts, exact_match
from evalkit import Case

CASE = Case("t1", "What is your return policy?", "Returns within 30 days.", metadata={"key_facts": ["30 days", "refund"]})


def test_exact_match_requires_identical_text():
    assert exact_match(CASE, "Returns within 30 days.").passed
    assert not exact_match(CASE, "Returns within 30 days").passed  # missing full stop


def test_contains_ignores_case():
    assert contains_key_facts(CASE, "A REFUND is possible within 30 DAYS.").passed


def test_contains_needs_every_fact():
    score = contains_key_facts(CASE, "You have 30 days.")
    assert not score.passed
    assert "refund" in score.reason


def test_contains_is_fooled_by_negation():
    # Documents a known weakness rather than a desired behaviour.
    assert contains_key_facts(CASE, "No refund is possible, not even within 30 days.").passed
