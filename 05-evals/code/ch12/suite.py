"""The regression suite: an evalkit run over a fixed dataset, with a stored baseline.

Run from the code/ folder:
    python -m ch12.suite smoke --prompt v1                  # run and report
    python -m ch12.suite smoke --prompt v1 --save-baseline  # accept this run as the baseline
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from evalkit import Case, RunResult, Score, load_cases, run_eval

from ch12.cache import CachedModel
from ch12.helpline import load_prompt, model, sha

HERE = Path(__file__).parent
SLICES = ["orders", "refunds", "shipping", "warranty"]
FRIENDLY_MARKERS = ("hi there", "hello", "happy to help", "sorry", "thanks for")


def correct(case: Case, output: str) -> Score:
    """Every required fact is in the answer."""
    missing = [fact for fact in case.expected["must"] if fact.lower() not in output.lower()]
    return Score("correct", 0.0 if missing else 1.0, f"missing {missing}" if missing else "")


def friendly(case: Case, output: str) -> Score:
    """A code-based stand-in for a tone judge: does the answer greet or apologise?"""
    ok = any(marker in output.lower() for marker in FRIENDLY_MARKERS)
    return Score("friendly", 1.0 if ok else 0.0)


def load_suite(suite: str) -> list[Case]:
    return load_cases(HERE / "data" / f"{suite}.jsonl")


def suite_fingerprint(suite: str) -> str:
    return sha((HERE / "data" / f"{suite}.jsonl").read_text())


def run_suite(suite: str, prompt_name: str, max_workers: int = 8) -> tuple[RunResult, dict]:
    """Run one suite against one prompt version. Returns the run and its metadata."""
    system = load_prompt(prompt_name)
    cached = CachedModel(model, HERE / ".cache" / "outputs.json")

    def task(question: str) -> str:
        return cached.complete(question, system=system).text

    start = time.perf_counter()
    run = run_eval(f"{suite}-{prompt_name}", task, load_suite(suite), [correct, friendly], max_workers=max_workers)
    cached.save()
    meta = {
        "suite": suite,
        "suite_sha": suite_fingerprint(suite),
        "prompt": prompt_name,
        "prompt_sha": sha(system),
        "model": cached.model_name,
        "cases": len(run.results),
        "model_calls": cached.misses,
        "cache_hits": cached.hits,
        "tokens": cached.tokens,
        "seconds": round(time.perf_counter() - start, 2),
    }
    return run, meta


def baseline_paths(suite: str) -> tuple[Path, Path]:
    return HERE / "baselines" / f"{suite}.json", HERE / "baselines" / f"{suite}.meta.json"


def print_slices(run: RunResult, scorer: str = "correct") -> None:
    failed = len(run.failures(scorer))
    print(f"{scorer}: overall {run.mean(scorer):.3f}  ({failed} of {len(run.results)} failed)")
    for tag in SLICES:
        n = sum(tag in r.case.tags for r in run.results)
        print(f"  {tag:<10}{run.mean(scorer, tag):.2f}  ({n} cases)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", choices=["smoke", "nightly"])
    parser.add_argument("--prompt", default="v1")
    parser.add_argument("--save-baseline", action="store_true")
    args = parser.parse_args()

    run, meta = run_suite(args.suite, args.prompt)
    print(f"suite {meta['suite']} ({meta['cases']} cases)  prompt {meta['prompt']} [{meta['prompt_sha']}]  model {meta['model']}")
    print(f"model calls: {meta['model_calls']}  served from cache: {meta['cache_hits']}  new tokens: {meta['tokens']}")
    print_slices(run, "correct")
    print(f"friendly: overall {run.mean('friendly'):.3f}")
    if args.save_baseline:
        run_path, meta_path = baseline_paths(args.suite)
        run.save(run_path)
        stable = {k: meta[k] for k in ("suite", "suite_sha", "prompt", "prompt_sha", "model", "cases")}
        meta_path.write_text(json.dumps(stable, indent=2) + "\n")
        print(f"baseline saved to {run_path.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
