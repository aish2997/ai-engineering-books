"""Run prompt versions over the test set.

    python -m ch03.run_versions          # pass count for every version
    python -m ch03.run_versions 2        # each answer and check for version 2
"""

from __future__ import annotations

import sys

from common import get_model

from .scripted_helpline import scripted_helpline
from .templates import load, policy
from .testset import Result, run

VERSIONS = [1, 2, 3, 4]


def results_for(version: int) -> list[Result]:
    return run(load("refund", version), get_model(scripted_helpline()), policy())


def summary() -> None:
    for version in VERSIONS:
        results = results_for(version)
        passed = sum(r.passed for r in results)
        failed = " ".join(r.case.id for r in results if not r.passed)
        print(f"refund v{version}: {passed:>2}/{len(results)} pass   failing: {failed or '-'}")


def detail(version: int) -> None:
    results = results_for(version)
    for r in results:
        print(f"{r.case.id} {'PASS' if r.passed else 'FAIL'}  {r.case.question}")
        print(f"    -> {r.answer}")
        if r.problems:
            print(f"    problems: {'; '.join(r.problems)}")
    print(f"\nrefund v{version}: {sum(r.passed for r in results)}/{len(results)} pass")


if __name__ == "__main__":
    detail(int(sys.argv[1])) if len(sys.argv) > 1 else summary()
