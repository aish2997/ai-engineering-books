"""Compare two prompt versions case by case.

    python -m ch03.diff_versions 2 3
"""

from __future__ import annotations

import sys

from .run_versions import results_for


def diff(old: int, new: int) -> tuple[list[str], list[str]]:
    before = {r.case.id: r.passed for r in results_for(old)}
    after = {r.case.id: r.passed for r in results_for(new)}
    fixed = [q for q in before if not before[q] and after[q]]
    broke = [q for q in before if before[q] and not after[q]]
    return fixed, broke


if __name__ == "__main__":
    old, new = int(sys.argv[1]), int(sys.argv[2])
    fixed, broke = diff(old, new)
    print(f"v{old} -> v{new}")
    print(f"  fixed: {' '.join(fixed) or '-'}")
    print(f"  broke: {' '.join(broke) or '-'}")
