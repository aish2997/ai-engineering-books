"""Step 2 and the glue: load the tagged dataset and run one Lexa version over it."""

from __future__ import annotations

from evalkit import Case, CaseResult, RunResult, load_cases, run_eval

from .judge import legal_correct
from .lexa import DATA, VERSIONS, Lexa
from .scorers import CODE_SCORERS

KINDS = ["single_clause", "multi_clause", "unanswerable", "clause_lookup"]
ALL_SCORERS = [*CODE_SCORERS, legal_correct]


def load_split(split: str) -> list[Case]:
    """`dev` is for day-to-day work and CI. `heldout` is read once, at release."""
    return [c for c in load_cases(DATA / "dataset.jsonl") if c.metadata["split"] == split]


def evaluate(version: str, split: str = "dev", scorers: list | None = None) -> RunResult:
    cases = load_split(split)
    return run_eval(f"lexa-{version} [{split}]", Lexa(VERSIONS[version]), cases, scorers or ALL_SCORERS)


def case_passes(result: CaseResult) -> bool:
    """A case passes only when every scorer passes it."""
    return result.error is None and all(s.passed for s in result.scores)


def pass_rate(run: RunResult, tag: str | None = None) -> tuple[int, int]:
    rows = [r for r in run.results if tag is None or tag in r.case.tags]
    return sum(case_passes(r) for r in rows), len(rows)


def main() -> None:
    cases = load_cases(DATA / "dataset.jsonl")
    print(f"Dataset: {len(cases)} cases")
    print(f"  {'slice':<15} {'dev':>4} {'heldout':>8}")
    for kind in KINDS:
        dev = sum(kind in c.tags and c.metadata["split"] == "dev" for c in cases)
        held = sum(kind in c.tags and c.metadata["split"] == "heldout" for c in cases)
        print(f"  {kind:<15} {dev:>4} {held:>8}")
    print(f"  {'total':<15} {len(load_split('dev')):>4} {len(load_split('heldout')):>8}")


if __name__ == "__main__":
    main()
