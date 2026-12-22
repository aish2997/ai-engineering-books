"""Exercise 4: the targets as a pytest suite, so CI fails when a change misses one.

Run from the code/ folder:  python -m pytest ch14/solutions/test_ex4_targets.py -q
"""

import pytest

from ch14.check_targets import TARGETS
from ch14.harness import FINAL, run_mix, summarise


@pytest.fixture(scope="module")
def summary():
    return summarise(FINAL, run_mix(FINAL))


@pytest.mark.parametrize("name", list(TARGETS))
def test_target(summary, name):
    measure, op, limit = TARGETS[name]
    value = measure(summary)
    assert value >= limit if op == ">=" else value <= limit, f"{name}: {value:.4f}, target {op} {limit}"
