"""evalkit: the smallest eval harness that is still useful.

Chapter 3 builds this file step by step. Later chapters import it.

The whole idea fits in one sentence: run a *task* (the system you are
testing) over a list of *cases*, hand each output to one or more *scorers*,
and collect the scores into a *run* you can summarise, save and compare.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable


@dataclass
class Case:
    """One test case: an input, and optionally what a good output looks like."""

    id: str
    input: Any
    expected: Any = None
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Score:
    """One scorer's verdict on one output. `value` runs from 0.0 to 1.0."""

    name: str
    value: float
    reason: str = ""

    @property
    def passed(self) -> bool:
        return self.value >= 1.0


Task = Callable[[Any], Any]
Scorer = Callable[[Case, Any], Score]


@dataclass
class CaseResult:
    case: Case
    output: Any
    scores: list[Score]
    error: str | None = None
    latency_s: float = 0.0

    def score(self, name: str) -> Score | None:
        return next((s for s in self.scores if s.name == name), None)


@dataclass
class RunResult:
    name: str
    results: list[CaseResult]

    def scorer_names(self) -> list[str]:
        names: list[str] = []
        for r in self.results:
            for s in r.scores:
                if s.name not in names:
                    names.append(s.name)
        return names

    def mean(self, scorer: str, tag: str | None = None) -> float:
        values = [
            s.value
            for r in self.results
            if tag is None or tag in r.case.tags
            for s in r.scores
            if s.name == scorer
        ]
        return sum(values) / len(values) if values else float("nan")

    def failures(self, scorer: str) -> list[CaseResult]:
        return [r for r in self.results if (s := r.score(scorer)) and not s.passed]

    def tags(self) -> list[str]:
        return sorted({t for r in self.results for t in r.case.tags})

    def to_dict(self) -> dict:
        return {"name": self.name, "results": [asdict(r) for r in self.results]}

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, default=str))

    @classmethod
    def load(cls, path: str | Path) -> "RunResult":
        raw = json.loads(Path(path).read_text())
        results = [
            CaseResult(
                case=Case(**r["case"]),
                output=r["output"],
                scores=[Score(**s) for s in r["scores"]],
                error=r.get("error"),
                latency_s=r.get("latency_s", 0.0),
            )
            for r in raw["results"]
        ]
        return cls(name=raw["name"], results=results)


def load_cases(path: str | Path) -> list[Case]:
    """Read cases from a JSON Lines file: one JSON object per line."""
    cases = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            cases.append(Case(**json.loads(line)))
    return cases


def save_cases(cases: Iterable[Case], path: str | Path) -> None:
    Path(path).write_text("".join(json.dumps(asdict(c)) + "\n" for c in cases))


def _run_one(task: Task, case: Case, scorers: list[Scorer]) -> CaseResult:
    start = time.perf_counter()
    try:
        output = task(case.input)
    except Exception as exc:  # a crash is a result too: record it, keep going
        return CaseResult(
            case=case,
            output=None,
            scores=[Score(name=getattr(s, "__name__", "scorer"), value=0.0, reason="task raised") for s in scorers],
            error=f"{type(exc).__name__}: {exc}",
            latency_s=time.perf_counter() - start,
        )
    latency = time.perf_counter() - start
    return CaseResult(case=case, output=output, scores=[s(case, output) for s in scorers], latency_s=latency)


def run_eval(
    name: str,
    task: Task,
    cases: list[Case],
    scorers: list[Scorer],
    max_workers: int = 1,
) -> RunResult:
    """Run `task` on every case and score each output with every scorer."""
    if max_workers <= 1:
        results = [_run_one(task, c, scorers) for c in cases]
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            results = list(pool.map(lambda c: _run_one(task, c, scorers), cases))
    return RunResult(name=name, results=results)


def print_report(run: RunResult, by_tag: bool = False) -> None:
    print(f"Run: {run.name}  ({len(run.results)} cases)")
    for scorer in run.scorer_names():
        failed = len(run.failures(scorer))
        print(f"  {scorer:<24} mean {run.mean(scorer):.2f}   failed {failed}/{len(run.results)}")
        if by_tag:
            for tag in run.tags():
                print(f"    [{tag}] {run.mean(scorer, tag):.2f}")
    errors = [r for r in run.results if r.error]
    if errors:
        print(f"  task errors: {len(errors)}")


def compare(baseline: RunResult, candidate: RunResult) -> dict[str, dict]:
    """Compare two runs over the same cases, scorer by scorer.

    For each scorer: the two means, the difference, and which case ids
    got worse ("regressed") or better ("fixed").
    """
    base = {r.case.id: r for r in baseline.results}
    report: dict[str, dict] = {}
    for scorer in candidate.scorer_names():
        regressed, fixed = [], []
        for r in candidate.results:
            before = base.get(r.case.id)
            if before is None:
                continue
            b, c = before.score(scorer), r.score(scorer)
            if b is None or c is None:
                continue
            if c.value < b.value:
                regressed.append(r.case.id)
            elif c.value > b.value:
                fixed.append(r.case.id)
        report[scorer] = {
            "baseline": baseline.mean(scorer),
            "candidate": candidate.mean(scorer),
            "delta": candidate.mean(scorer) - baseline.mean(scorer),
            "regressed": regressed,
            "fixed": fixed,
        }
    return report
