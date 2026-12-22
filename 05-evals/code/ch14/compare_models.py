"""Compare models on the same cases: quality per slice, cost and latency.

Run with `python -m ch14.compare_models`.
"""

from __future__ import annotations

import statistics
from pathlib import Path

from evalkit import Case, RunResult, load_cases, run_eval

from .models import BARE_PROMPT, FINETUNE, FRONTIER, SMALL_BASE, ModelSpec, make_task
from .scorers import med_precision, med_recall, note_correct

DATA = Path(__file__).parent / "data"
SLICES = ["in-distribution", "general-practice", "cardiology", "paediatrics",
          "rare-specialty", "nephrology", "rheumatology", "spanish"]


def run_model(spec: ModelSpec, cases: list[Case], system: str | None = None) -> RunResult:
    return run_eval(spec.name, make_task(spec, system), cases, [med_recall, med_precision, note_correct])


def cost_per_1000(run: RunResult) -> float:
    return 1000 * statistics.mean(r.output["cost_usd"] for r in run.results)


def latency(run: RunResult) -> tuple[float, float]:
    """Median and 95th-percentile latency in seconds."""
    times = sorted(r.output["latency_s"] for r in run.results)
    return statistics.median(times), times[int(0.95 * (len(times) - 1))]


def slice_table(runs: list[RunResult], scorer: str, slices: list[str]) -> None:
    print(f"{scorer:<18}{'n':>4}" + "".join(f"{r.name:>20}" for r in runs))
    for tag in slices:
        n = sum(tag in r.case.tags for r in runs[0].results)
        indent = "" if tag in ("in-distribution", "rare-specialty", "spanish") else "  "
        print(f"{indent + tag:<18}{n:>4}" + "".join(f"{r.mean(scorer, tag):>20.2f}" for r in runs))


def summary_table(runs: list[RunResult]) -> None:
    print(f"{'model':<20}{'recall':>8}{'precision':>11}{'correct':>9}{'$/1,000':>10}{'$/1,000 correct':>17}"
          f"{'p50 s':>7}{'p95 s':>7}")
    for run in runs:
        correct, cost = run.mean("note_correct"), cost_per_1000(run)
        p50, p95 = latency(run)
        print(f"{run.name:<20}{run.mean('med_recall'):>8.2f}{run.mean('med_precision'):>11.2f}{correct:>9.2f}"
              f"{cost:>10.2f}{cost / correct:>17.2f}{p50:>7.2f}{p95:>7.2f}")


def main() -> None:
    cases = load_cases(DATA / "test.jsonl")
    held_out = [c for c in cases if "in-distribution" in c.tags]

    print("== 1. Held-out set only (120 cases, same distribution as the training data) ==")
    summary_table([run_model(spec, held_out) for spec in (FRONTIER, SMALL_BASE, FINETUNE)])

    print("\n== 2. Why each model gets its own prompt ==")
    bare = run_model(FRONTIER, held_out, system=BARE_PROMPT)
    adapted = run_model(FRONTIER, held_out)
    print(f"frontier-large-v1 with the fine-tune's one-line prompt: recall {bare.mean('med_recall'):.2f}")
    print(f"frontier-large-v1 with its own detailed prompt:         recall {adapted.mean('med_recall'):.2f}")

    print("\n== 3. Full test set (190 cases), medication recall per slice ==")
    runs = [run_model(spec, cases) for spec in (FRONTIER, SMALL_BASE, FINETUNE)]
    slice_table(runs, "med_recall", SLICES)

    print("\n== 4. Quality, cost and latency side by side (full test set) ==")
    summary_table(runs)


if __name__ == "__main__":
    main()
