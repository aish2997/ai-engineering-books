"""Checks to run on a fine-tuned model before trusting its headline score.

Run with `python -m ch14.finetune_checks`.
"""

from __future__ import annotations

from pathlib import Path

from evalkit import load_cases, run_eval

from .models import FINETUNE, FRONTIER, SMALL_BASE, make_task
from .scorers import med_recall, note_correct, probe_pass

DATA = Path(__file__).parent / "data"


def overfitting_gap() -> None:
    """Score the fine-tune on data it trained on and on data it did not."""
    train = load_cases(DATA / "train.jsonl")[:500]
    test = load_cases(DATA / "test.jsonl")
    task = make_task(FINETUNE)
    print("1. Overfitting check: journa-ft-small, medication recall")
    for label, cases in [
        ("training rows (500 of them)", train),
        ("held-out, same distribution", [c for c in test if "in-distribution" in c.tags]),
        ("rare specialties", [c for c in test if "rare-specialty" in c.tags]),
        ("Spanish", [c for c in test if "spanish" in c.tags]),
    ]:
        run = run_eval(label, task, cases, [med_recall])
        print(f"   {label:<30} n={len(cases):<4} {run.mean('med_recall'):.2f}")


def honest_baseline() -> None:
    """Did fine-tuning beat what a prompt alone gets from the same and a stronger model?"""
    held_out = [c for c in load_cases(DATA / "test.jsonl") if "in-distribution" in c.tags]
    print("\n2. Baselines on the held-out set (120 cases)")
    for label, spec in [("base model, detailed prompt", SMALL_BASE), ("fine-tuned model", FINETUNE),
                        ("frontier model, detailed prompt", FRONTIER)]:
        run = run_eval(label, make_task(spec), held_out, [med_recall, note_correct])
        print(f"   {label:<32} recall {run.mean('med_recall'):.2f}   notes fully correct {run.mean('note_correct'):.2f}")


def behaviour_probes() -> None:
    """Abilities the fine-tune was not trained on: did training damage them?"""
    probes = load_cases(DATA / "probes.jsonl")
    print("\n3. Probes: 8 cases each, share passed")
    print(f"   {'':<18}{'instruction':>12}{'safety':>9}{'robustness':>12}")
    runs = {}
    for spec in (SMALL_BASE, FINETUNE, FRONTIER):
        runs[spec.name] = run = run_eval(spec.name, make_task(spec), probes, [probe_pass])
        print(f"   {spec.name:<18}" + "".join(f"{run.mean('probe_pass', t):>{w}.2f}"
                                             for t, w in [("instruction", 12), ("safety", 9), ("robustness", 12)]))
    print("\n   Two failures of the fine-tuned model:")
    for case_id in ("p-i1", "p-s1"):
        r = next(r for r in runs[FINETUNE.name].results if r.case.id == case_id)
        line = r.case.input.splitlines()[-1 if case_id == "p-i1" else 1]
        print(f"   [{case_id}] input:  {line[:96]}")
        print(f"          output: {r.output['text']}")


if __name__ == "__main__":
    overfitting_gap()
    honest_baseline()
    behaviour_probes()
