"""The case: one question, 20 runs, several different answers.

Run from the code/ folder:  python -m ch01.twenty_runs
"""

from __future__ import annotations

import random
import re
from collections import Counter

from ch01.sampler import END, generate

QUESTION = "How long does standard shipping take?"
POLICY_DAYS = "3-5"  # the shop's real policy: 3-5 business days, free over $50
POLICY_FREE_OVER = "$50"

# A second question, "What is the restocking fee for an opened item?", again
# with no policy in the prompt. The shop's real fee is 15%. In this table the
# most likely answer is a different, equally plausible number.
RESTOCKING_TABLE: dict[str, dict[str, float]] = {
    "<start>": {"Opened": 1.0},
    "Opened": {" items": 1.0},
    " items": {" have": 1.0},
    " have": {" a": 1.0},
    " a": {" 10%": 0.45, " 15%": 0.35, " 20%": 0.20},
    " 10%": {" restocking": 1.0},
    " 15%": {" restocking": 1.0},
    " 20%": {" restocking": 1.0},
    " restocking": {" fee": 1.0},
    " fee": {".": 1.0},
    ".": {END: 1.0},
}


def describe(text: str, stop: str) -> str:
    """Label one answer by what is right or wrong about its content."""
    if stop == "max_tokens":
        return "cut off"
    days = re.search(r"\d+-\d+|a week", text)
    claim = days.group(0) if days else "?"
    labels = ["days right" if claim == POLICY_DAYS else f"days wrong ({claim})"]
    threshold = re.search(r"over (\$\d+)", text)
    if threshold:
        ok = threshold.group(1) == POLICY_FREE_OVER
        labels.append("free-shipping right" if ok else f"free-shipping wrong ({threshold.group(1)})")
    return ", ".join(labels)


def run(n: int, seed: int, **settings) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    return [generate(rng, **settings) for _ in range(n)]


def report(title: str, answers: list[tuple[str, str]]) -> None:
    print(title)
    counts = Counter(answers)
    for (text, stop), count in counts.most_common():
        print(f"  {count:>2} x  {text}   <- {describe(text, stop)}")
    fully_right = sum(
        count for (text, stop), count in counts.items() if "wrong" not in describe(text, stop) and stop == "end_turn"
    )
    print(f"  distinct answers: {len(counts)}; {fully_right}/{len(answers)} runs contain no wrong fact\n")


def main() -> None:
    print(f"Question: {QUESTION}\n")
    report("20 runs, temperature 1.0", run(20, seed=11))
    report("20 runs, temperature 1.0, top_p 0.8", run(20, seed=11, top_p=0.8))
    report("20 runs, temperature 0", run(20, seed=11, temperature=0))

    print("Question: What is the restocking fee for an opened item?\n")
    report_fee("20 runs, temperature 1.0", run(20, seed=11, table=RESTOCKING_TABLE))
    report_fee("20 runs, temperature 0", run(20, seed=11, temperature=0, table=RESTOCKING_TABLE))


def report_fee(title: str, answers: list[tuple[str, str]]) -> None:
    print(title)
    for (text, _), count in Counter(answers).most_common():
        verdict = "right" if "15%" in text else "wrong"
        print(f"  {count:>2} x  {text}   <- {verdict}")
    print()


if __name__ == "__main__":
    main()
