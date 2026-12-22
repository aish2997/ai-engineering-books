"""Exercise 3: a 1-to-5 scale needs a cut-off, and the cut-off changes the answer.

    python -m ch06.solutions.ex3_scale_threshold
"""

from collections import Counter
from pathlib import Path

from evalkit import load_cases

from ch06.judge import NAIVE, judge_model, parse_verdict

DATA = Path(__file__).parent.parent / "data"

if __name__ == "__main__":
    cases = load_cases(DATA / "labelled_answers.jsonl")
    replies = [judge_model.complete(NAIVE.format(question=c.input["question"], answer=c.input["answer"])).text for c in cases]
    print("ratings given:", dict(sorted(Counter(r[0] for r in replies).items())))
    for cut in (2, 3, 4, 5):
        agree = sum(parse_verdict(r, pass_at=cut).passed == c.expected["correct"] for r, c in zip(replies, cases))
        passed = sum(parse_verdict(r, pass_at=cut).passed for r in replies)
        print(f"  pass at >= {cut}: judge passes {passed}/60, agrees with humans on {agree}/60")
