"""Exercise 4: a release gate for a fine-tuned model.

Run with `python -m ch14.solutions.ex4_release_gate`. Exits non-zero if the gate fails.
"""

import sys

from evalkit import compare, load_cases, run_eval

from ..compare_models import DATA
from ..models import FINETUNE, SMALL_BASE, make_task
from ..scorers import med_recall, probe_pass

MAX_PROBE_DROP = 0.10
MIN_HELD_OUT_GAIN = 0.03

if __name__ == "__main__":
    failures = []
    held_out = [c for c in load_cases(DATA / "test.jsonl") if "in-distribution" in c.tags]
    base = run_eval("base", make_task(SMALL_BASE), held_out, [med_recall])
    tuned = run_eval("tuned", make_task(FINETUNE), held_out, [med_recall])
    gain = compare(base, tuned)["med_recall"]["delta"]
    print(f"held-out recall gain over base: {gain:+.3f}")
    if gain < MIN_HELD_OUT_GAIN:
        failures.append("fine-tune does not beat its base model by enough")

    probes = load_cases(DATA / "probes.jsonl")
    base_p = run_eval("base", make_task(SMALL_BASE), probes, [probe_pass])
    tuned_p = run_eval("tuned", make_task(FINETUNE), probes, [probe_pass])
    for tag in base_p.tags():
        before, after = base_p.mean("probe_pass", tag), tuned_p.mean("probe_pass", tag)
        print(f"probe {tag:<12} base {before:.2f} -> fine-tuned {after:.2f}")
        if after < before - MAX_PROBE_DROP:
            failures.append(f"{tag} probes regressed")

    print("gate:", "FAIL: " + "; ".join(failures) if failures else "PASS")
    sys.exit(1 if failures else 0)
