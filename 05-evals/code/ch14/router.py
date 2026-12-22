"""Route each transcript to the cheap fine-tune or the frontier model, and evaluate the whole thing.

Run with `python -m ch14.router`.
"""

from __future__ import annotations

from pathlib import Path

from evalkit import Case, RunResult, load_cases, run_eval

from .compare_models import SLICES, cost_per_1000, latency, run_model, slice_table
from .models import FINETUNE, FRONTIER, make_task
from .scorers import med_precision, med_recall, note_correct

DATA = Path(__file__).parent / "data"

TRAINED_DEPARTMENTS = {"general-practice", "cardiology", "paediatrics"}
SPANISH_WORDS = {"el", "la", "de", "que", "con", "por", "días", "hoy", "su", "en", "tomar", "vamos"}

# The book's example of Journa's production traffic. The test set deliberately
# over-samples the rare slices, so averages must be re-weighted to this mix.
PRODUCTION_MIX = {"in-distribution": 0.86, "rare-specialty": 0.09, "spanish": 0.05}


def looks_spanish(transcript: str) -> bool:
    words = transcript.lower().split()
    return sum(w.strip(".,¿?") in SPANISH_WORDS for w in words) / len(words) > 0.08


def choose(transcript: str, department: str) -> str:
    """Use the fine-tune only where its training data covers the input."""
    if department in TRAINED_DEPARTMENTS and not looks_spanish(transcript):
        return FINETUNE.name
    return FRONTIER.name


def make_routed_task():
    tasks = {FINETUNE.name: make_task(FINETUNE), FRONTIER.name: make_task(FRONTIER)}

    def task(request: dict) -> dict:
        route = choose(request["transcript"], request["department"])
        return {**tasks[route](request["transcript"]), "route": route}

    return task


def run_router(cases: list[Case]) -> RunResult:
    # In production the department comes with the request (the clinic's booking
    # system knows it), so the routed task takes it as part of the input.
    requests = [Case(c.id, {"transcript": c.input, "department": c.metadata["department"]}, c.expected, c.tags)
                for c in cases]
    return run_eval("router", make_routed_task(), requests, [med_recall, med_precision, note_correct])


def weighted(run: RunResult, value) -> float:
    """Average a per-case value using production traffic shares instead of test-set counts."""
    total = 0.0
    for tag, share in PRODUCTION_MIX.items():
        rows = [r for r in run.results if tag in r.case.tags]
        total += share * sum(value(r) for r in rows) / len(rows)
    return total


def main() -> None:
    cases = load_cases(DATA / "test.jsonl")
    runs = [run_model(FRONTIER, cases), run_model(FINETUNE, cases), run_router(cases)]
    router = runs[-1]

    print("== Routing decisions ==")
    for tag in ("in-distribution", "rare-specialty", "spanish"):
        rows = [r for r in router.results if tag in r.case.tags]
        to_ft = sum(r.output["route"] == FINETUNE.name for r in rows)
        print(f"  {tag:<18} {to_ft:>3} to fine-tune, {len(rows) - to_ft:>3} to frontier")

    print("\n== Medication recall per slice ==")
    slice_table(runs, "med_recall", SLICES)

    print("\n== At production traffic mix (86% common, 9% rare specialty, 5% Spanish) ==")
    print(f"{'option':<20}{'recall':>8}{'correct':>9}{'$/1,000':>10}{'$/1,000 correct':>17}{'p50 s':>7}{'p95 s':>7}")
    for run in runs:
        recall = weighted(run, lambda r: r.score("med_recall").value)
        correct = weighted(run, lambda r: r.score("note_correct").value)
        cost = 1000 * weighted(run, lambda r: r.output["cost_usd"])
        p50, p95 = latency(run)
        print(f"{run.name:<20}{recall:>8.3f}{correct:>9.3f}{cost:>10.2f}{cost / correct:>17.2f}{p50:>7.2f}{p95:>7.2f}")
    print(f"\n(unweighted test-set cost per 1,000 for the router: ${cost_per_1000(router):.2f})")


if __name__ == "__main__":
    main()
