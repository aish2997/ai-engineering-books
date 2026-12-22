"""The demo set versus a wider set of 30 cases.

Run from the code/ folder:  python -m ch01.demo_vs_eval
"""

from __future__ import annotations

import json
from pathlib import Path

from ch01.helpline import PROMPT_V1, answer

CASES_PATH = Path(__file__).parent / "data" / "helpline_cases.jsonl"


def load_cases() -> list[dict]:
    return [json.loads(line) for line in CASES_PATH.read_text().splitlines() if line.strip()]


def is_correct(case: dict, reply: str) -> bool:
    """The whole check: does the reply contain the fact we need?"""
    return case["must_contain"].lower() in reply.lower()


def count_correct(cases: list[dict], system_prompt: str) -> int:
    return sum(is_correct(c, answer(c["question"], system_prompt)) for c in cases)


def main() -> None:
    cases = load_cases()
    demo = [c for c in cases if c["demo"]]

    print("The ten demo questions")
    print(f"  correct: {count_correct(demo, PROMPT_V1)}/{len(demo)}")

    print("\nAll thirty cases")
    correct = count_correct(cases, PROMPT_V1)
    print(f"  correct: {correct}/{len(cases)}  ({correct / len(cases):.0%})")

    print("\nBy topic (demo questions / all cases)")
    for topic in ["orders", "shipping", "refunds", "warranty"]:
        in_topic = [c for c in cases if c["topic"] == topic]
        in_demo = [c for c in in_topic if c["demo"]]
        print(
            f"  {topic:<9} {count_correct(in_demo, PROMPT_V1)}/{len(in_demo)}"
            f"    {count_correct(in_topic, PROMPT_V1)}/{len(in_topic)}"
        )

    print("\nFailures")
    for c in cases:
        reply = answer(c["question"], PROMPT_V1)
        if not is_correct(c, reply):
            print(f"  [{c['id']}] {c['question']}")
            print(f"       said:   {reply}")
            print(f"       needed: {c['must_contain']!r}")


if __name__ == "__main__":
    main()
