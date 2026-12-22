"""Exercise 4: tests for the agreement functions.

    python -m pytest ch07/solutions/test_agreement.py -q
"""

import pytest

from ch07.agreement import cohens_kappa, raw_agreement


def test_perfect_agreement_is_one():
    pairs = [("pass", "pass")] * 6 + [("fail", "fail")] * 4
    assert raw_agreement(pairs) == 1.0
    assert cohens_kappa(pairs) == pytest.approx(1.0)


def test_independent_labels_give_zero():
    # Each reviewer passes half, and the labels are unrelated: 25 in every cell.
    pairs = [(a, b) for a in ("pass", "fail") for b in ("pass", "fail")] * 25
    assert raw_agreement(pairs) == 0.5
    assert cohens_kappa(pairs) == pytest.approx(0.0)


def test_opposite_labels_give_minus_one():
    pairs = [("pass", "fail")] * 5 + [("fail", "pass")] * 5
    assert cohens_kappa(pairs) == pytest.approx(-1.0)


def test_worked_example_from_the_chapter():
    pairs = [("pass", "pass")] * 39 + [("pass", "fail")] * 3 + [("fail", "pass")] * 20 + [("fail", "fail")] * 18
    assert raw_agreement(pairs) == pytest.approx(0.7125)
    assert cohens_kappa(pairs) == pytest.approx(0.411, abs=0.001)


def test_three_labels():
    pairs = [("pass", "pass")] * 5 + [("fail", "fail")] * 3 + [("unsure", "unsure")] * 1 + [("unsure", "fail")] * 1
    assert 0 < cohens_kappa(pairs) < 1


def test_one_label_only_does_not_divide_by_zero():
    assert cohens_kappa([("pass", "pass")] * 10) == 1.0
