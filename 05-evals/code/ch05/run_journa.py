"""Run Journa over the transcript cases and report every scorer separately.

    python -m ch05.run_journa
"""

from __future__ import annotations

from pathlib import Path

from evalkit import RunResult, load_cases, run_eval

from .journa import journa
from .scorers import ALL_SCORERS, medication_counts, med_key, parse_record, prf

DATA = Path(__file__).parent / "data"
TAGS = ["no_meds", "one_med", "multi_med", "existing_meds", "allergy", "dose_change"]


def table(run: RunResult) -> None:
    """One row per scorer, one column per tag. Each cell is a mean over cases."""
    counts = {t: sum(t in r.case.tags for r in run.results) for t in TAGS}
    print(f"{'scorer':<20}{'all':>6}" + "".join(f"{t:>15}" for t in TAGS))
    print(f"{'(cases)':<20}{len(run.results):>6}" + "".join(f"{counts[t]:>15}" for t in TAGS))
    for scorer in run.scorer_names():
        print(f"{scorer:<20}{run.mean(scorer):>6.2f}" + "".join(f"{run.mean(scorer, t):>15.2f}" for t in TAGS))


def pooled(run: RunResult, normalise: bool = True) -> tuple[int, int, int]:
    """Add up medication counts over every case before dividing."""
    totals = [0, 0, 0]
    for r in run.results:
        for i, n in enumerate(medication_counts(r.case.expected, parse_record(r.output), normalise)):
            totals[i] += n
    return totals[0], totals[1], totals[2]


def run() -> RunResult:
    return run_eval("journa-v1", journa, load_cases(DATA / "journa_cases.jsonl"), ALL_SCORERS)


if __name__ == "__main__":
    result = run()
    table(result)

    print("\nMedications, pooled over all cases")
    for label, normalise in (("with normalisation", True), ("without normalisation", False)):
        tp, fp, fn = pooled(result, normalise)
        p, r, f1 = prf(tp, fp, fn)
        print(f"  {label:<22} tp={tp:<3} fp={fp:<3} fn={fn:<3} precision {p:.0%}  recall {r:.0%}  F1 {f1:.0%}")

    print("\nMissed medications")
    for r in result.results:
        record = parse_record(r.output)
        got = {med_key(m) for m in record["medications"]} if record else set()
        for m in r.case.expected["medications"]:
            if med_key(m) not in got:
                print(f"  {r.case.id}  {m['name'] + ' ' + m['dose'] + ' ' + m['frequency']:<34} {', '.join(r.case.tags)}")

    print("\nFailures of the hard checks")
    for name in ("schema_valid", "no_invented_meds"):
        for r in result.failures(name):
            print(f"  {name:<17} {r.case.id}  {r.score(name).reason}")
