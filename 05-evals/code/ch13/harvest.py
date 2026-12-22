"""Close the loop: turn low-scoring production traces into new offline cases.

Run from the code/ folder:  python -m ch13.harvest
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from evalkit import Case, RunResult, save_cases

from ch13.online_scoring import SCORERS, score_sample
from ch13.simulate import generate

DATA = Path(__file__).parent / "data"
PER_DAY = 1  # at most one new case per failure type per day, so one common failure cannot flood the dataset


def failure_tags(result) -> list[str]:
    tags = [f"failed-{s.name}" for s in result.scores if not s.passed]
    if result.case.input["thumbs"] == "down":
        tags.append("thumbs-down")
    return tags


def harvest(run: RunResult) -> list[Case]:
    cases, taken, seen_questions = [], Counter(), set()
    for r in run.results:
        tags = failure_tags(r)
        question = r.case.input["question"]
        if not tags or question.lower() in seen_questions:  # skip passes and duplicates
            continue
        keys = [(tag, r.case.input["day"]) for tag in tags]
        if all(taken[k] >= PER_DAY for k in keys):
            continue
        seen_questions.add(question.lower())
        taken.update(keys)
        cases.append(Case(
            id=f"prod-{r.case.id}",
            input=question,
            expected=None,  # a person writes the reference answer before the case joins the suite
            tags=["from-production", r.case.input["question_type"], *tags],
            metadata={
                "observed_answer": r.output,
                "observed_context": r.case.input["context"],
                "day": r.case.input["day"],
                "needs_reference": True,
            },
        ))
    return cases


def main() -> None:
    log = generate(days=14, seed=11, experiment=None, drift_from_day=10)
    run = score_sample(log, rate=0.20, name="harvest")
    failing = [r for r in run.results if failure_tags(r)]
    cases = harvest(run)
    save_cases(cases, DATA / "new_cases.jsonl")

    print(f"scored traces: {len(run.results)}   with a failure signal: {len(failing)}   new cases kept: {len(cases)}")
    counts = Counter(t for c in cases for t in c.tags if t.startswith(("failed", "thumbs")))
    for tag, n in sorted(counts.items()):
        print(f"  {tag:<26}{n}")
    print(f"  {'multi-document':<26}{sum('multi' in c.tags for c in cases)}")
    example = next(c for c in cases if "Kestrel" in c.input)
    print(f"\nexample new case {example.id}  tags {example.tags}")
    print(f"  input: {example.input}")
    print(f"  observed answer: {example.metadata['observed_answer']}")
    print("saved to ch13/data/new_cases.jsonl")


if __name__ == "__main__":
    main()
