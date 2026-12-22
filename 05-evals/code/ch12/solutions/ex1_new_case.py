"""Exercise 1: turn a bug report into a regression case and try it on both prompts.

Bug report: "The bot told a customer whose phone got wet in the rain that the
damage is covered by the warranty." Water damage is accidental damage: not covered.

Run from the code/ folder:  python -m ch12.solutions.ex1_new_case
"""

import json
from dataclasses import asdict

from evalkit import Case, run_eval

from ch12.helpline import load_prompt, model
from ch12.suite import correct

NEW_CASE = Case(
    id="warranty-bug-140",
    input="My phone got wet in the rain and now it won't turn on. Is that covered?",
    expected={"must": ["not covered"]},
    tags=["warranty", "bug-140"],
    metadata={"template": "bug", "source": "support ticket, 14 November"},
)


def main() -> None:
    print("line to append to data/smoke.jsonl and data/nightly.jsonl:")
    print(json.dumps(asdict(NEW_CASE)))
    for prompt_name in ("v1", "v2"):
        system = load_prompt(prompt_name)
        run = run_eval(prompt_name, lambda q: model.complete(q, system=system).text, [NEW_CASE], [correct])
        result = run.results[0]
        print(f"{prompt_name}: {'pass' if result.scores[0].passed else 'FAIL'}  {result.output}")
    print("After appending the case, re-record the baseline: the gate refuses to compare runs over different datasets.")


if __name__ == "__main__":
    main()
