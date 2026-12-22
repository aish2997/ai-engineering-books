"""Run the same Helpline against the old and the new dataset.

    python -m ch04.run_baseline
"""

from __future__ import annotations

from pathlib import Path

from evalkit import load_cases, print_report, run_eval

from .helpline import contains_key_facts, helpline

DATA = Path(__file__).parent / "data"

if __name__ == "__main__":
    v1 = run_eval("helpline on v1", helpline, load_cases(DATA / "helpline_v1.jsonl"), [contains_key_facts])
    v2 = run_eval("helpline on v2", helpline, load_cases(DATA / "helpline_v2.jsonl"), [contains_key_facts])
    print_report(v1, by_tag=True)
    print()
    print_report(v2, by_tag=True)

    print("\nv2 pass rate by where the case came from")
    for source in ("handwritten", "logs", "synthetic"):
        rows = [r for r in v2.results if r.case.metadata["source"] == source]
        passed = sum(r.scores[0].passed for r in rows)
        print(f"  {source:<12} {passed:>3}/{len(rows):<3} {passed / len(rows):.0%}")

    print("\nThree multi_intent failures from the logs")
    shown = [r for r in v2.failures("contains_key_facts") if "multi_intent" in r.case.tags and r.case.metadata["source"] == "logs"]
    for r in shown[:3]:
        print(f"  {r.case.id}: {r.case.input}\n    -> {r.output}\n    {r.scores[0].reason}")
