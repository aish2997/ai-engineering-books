"""Compression: a one-line-per-clause outline, and what it loses.

Run from the code/ folder:  python -m ch06.compress
"""

from __future__ import annotations

from common import estimate_tokens

from .context import outline
from .contract import load_clauses, load_text


def main() -> None:
    clauses = load_clauses()
    summary = outline(clauses)
    whole = estimate_tokens(load_text())
    print(f"whole contract: {whole:,} tokens   outline: {estimate_tokens(summary):,} tokens "
          f"({estimate_tokens(summary) / whole:.0%})\n")
    lines = summary.split("\n")
    for number in (12, 13, 19):
        print(lines[number - 1])
    print()
    for needle in ("two (2) times", "twenty-five percent (25%)", "shall not exceed the Fees paid"):
        print(f"outline contains {needle!r}: {needle in summary}")


if __name__ == "__main__":
    main()
