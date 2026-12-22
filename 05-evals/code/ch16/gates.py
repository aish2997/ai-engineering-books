"""Step 7: the regression suite's release gate, with a threshold per slice.

    python -m ch16.gates v3 v2     # candidate, then the version it replaces

Exits with status 1 when any gate fails, which is what makes CI block the merge.
"""

from __future__ import annotations

import sys

from evalkit import RunResult

from .suite import case_passes, evaluate, pass_rate

# (slice, scorer or None for "every scorer passes", minimum pass rate)
GATES: list[tuple[str | None, str | None, float]] = [
    ("unanswerable", None, 1.00),  # an invented answer is the failure lawyers fear most
    ("single_clause", None, 0.90),
    ("multi_clause", None, 0.75),
    ("clause_lookup", None, 0.80),
    (None, "citation_exists", 1.00),  # cheap, deterministic, no excuse for a miss
    (None, "quote_in_source", 1.00),
]


def check_gates(run: RunResult, previous: RunResult | None = None) -> list[tuple[str, str, bool]]:
    """Return one (gate, measured, ok) row per gate."""
    rows = []
    for tag, scorer, minimum in GATES:
        if scorer is None:
            k, n = pass_rate(run, tag)
        else:
            n = len(run.results)
            k = n - len(run.failures(scorer))
        rows.append((f"{tag or 'all cases'}: {scorer or 'every scorer'} >= {minimum:.2f}", f"{k}/{n} = {k / n:.2f}", k / n >= minimum))
    if previous is not None:
        was_passing = {r.case.id for r in previous.results if case_passes(r)}
        broken = [r.case.id for r in run.results if r.case.id in was_passing and not case_passes(r)]
        rows.append(("no case that passed before fails now", f"{len(broken)} broken {broken or ''}".strip(), not broken))
    return rows


def main(version: str = "v3", previous: str | None = "v2") -> bool:
    run = evaluate(version)
    rows = check_gates(run, evaluate(previous) if previous else None)
    print(f"Release gate: lexa-{version} on the dev split ({len(run.results)} cases)")
    for gate, measured, ok in rows:
        print(f"  {'PASS' if ok else 'FAIL'}  {gate:<46} {measured}")
    passed = all(ok for _, _, ok in rows)
    print(f"  => {'gate passed' if passed else 'GATE FAILED: do not merge'}")
    return passed


if __name__ == "__main__":
    args = sys.argv[1:]
    sys.exit(0 if main(*(args or ["v3", "v2"])) else 1)
