"""Every noun from chapter 2, built by hand and used once.

No harness here on purpose: the point is to see that a case, a score, a run
and a metric are ordinary data. Chapter 3 turns this into a reusable harness.

Run from the code/ folder:  python -m ch02.anatomy
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from ch02.journa import SYSTEM_V1, SYSTEM_V2, write_note

CASES_PATH = Path(__file__).parent / "data" / "journa_cases.jsonl"


@dataclass
class Case:
    """One test case: an input and what a good output should contain."""

    id: str
    input: str  # the transcript
    expected: dict  # the reference answer, here {"medications": [...]}


@dataclass
class Score:
    """One scorer's verdict on one output."""

    name: str
    value: float  # 1.0 = pass, 0.0 = fail
    reason: str = ""


def load_dataset() -> list[Case]:
    lines = CASES_PATH.read_text().splitlines()
    return [Case(**json.loads(line)) for line in lines if line.strip()]


def medications_listed(case: Case, output: str) -> Score:
    """A deliberately trivial scorer: is every expected drug name in the note?"""
    missing = [m for m in case.expected["medications"] if m.lower() not in output.lower()]
    if missing:
        return Score("medications_listed", 0.0, f"missing: {', '.join(missing)}")
    return Score("medications_listed", 1.0)


def run(name: str, system_prompt: str, dataset: list[Case], scorer: Callable[[Case, str], Score]) -> dict:
    """One run: the task over every case, each output scored, a trace kept."""
    results = []
    for case in dataset:
        reply = write_note(case.input, system_prompt)  # the task
        score = scorer(case, reply.text)
        trace = {
            "case_id": case.id,
            "steps": [
                {
                    "step": "model_call",
                    "model": reply.model,
                    "system_prompt": system_prompt,
                    "prompt": case.input,
                    "output": reply.text,
                    "input_tokens": reply.input_tokens,
                    "output_tokens": reply.output_tokens,
                }
            ],
        }
        results.append({"case": case, "output": reply.text, "score": score, "trace": trace})
    return {"name": name, "results": results}


def pass_rate(run_: dict) -> float:
    """The metric: the share of cases whose score is a pass."""
    scores = [r["score"].value for r in run_["results"]]
    return sum(scores) / len(scores)


def print_run(run_: dict) -> None:
    print(f"Run: {run_['name']}")
    for r in run_["results"]:
        score: Score = r["score"]
        verdict = "pass" if score.value == 1.0 else "FAIL"
        print(f"  {r['case'].id}  {verdict}  {score.reason}")
    tokens_in = sum(r["trace"]["steps"][0]["input_tokens"] for r in run_["results"])
    tokens_out = sum(r["trace"]["steps"][0]["output_tokens"] for r in run_["results"])
    print(f"  pass rate: {pass_rate(run_):.2f}    tokens: {tokens_in} in, {tokens_out} out")


def main() -> None:
    dataset = load_dataset()
    print(f"Dataset: {len(dataset)} cases\n")

    baseline = run("journa-prompt-v1", SYSTEM_V1, dataset, medications_listed)
    print_run(baseline)
    print()
    candidate = run("journa-prompt-v2", SYSTEM_V2, dataset, medications_listed)
    print_run(candidate)

    print("\nComparison against the baseline")
    print(f"  pass rate: {pass_rate(baseline):.2f} -> {pass_rate(candidate):.2f}")
    for before, after in zip(baseline["results"], candidate["results"]):
        if before["score"].value != after["score"].value:
            change = "fixed" if after["score"].value > before["score"].value else "regressed"
            print(f"  {before['case'].id}: {change}")

    print("\nOne trace (case j3, baseline run)")
    step = baseline["results"][2]["trace"]["steps"][0]
    print(f"  step:          {step['step']}")
    print(f"  model:         {step['model']}")
    print(f"  system prompt: {step['system_prompt'].splitlines()[-1]}")
    print(f"  prompt:        {step['prompt'].splitlines()[1]}")
    print(f"  output:        {step['output'].splitlines()[1]}")
    print(f"  tokens:        {step['input_tokens']} in, {step['output_tokens']} out")


if __name__ == "__main__":
    main()
