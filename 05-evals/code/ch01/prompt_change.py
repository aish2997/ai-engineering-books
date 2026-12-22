"""One prompt change, measured on the same 30 cases before and after.

Run from the code/ folder:  python -m ch01.prompt_change
"""

from __future__ import annotations

from ch01.demo_vs_eval import is_correct, load_cases
from ch01.helpline import PROMPT_V1, PROMPT_V2, answer


def main() -> None:
    cases = load_cases()
    fixed, broken = [], []
    correct_v1 = correct_v2 = 0

    for case in cases:
        reply_v1 = answer(case["question"], PROMPT_V1)
        reply_v2 = answer(case["question"], PROMPT_V2)
        ok_v1, ok_v2 = is_correct(case, reply_v1), is_correct(case, reply_v2)
        correct_v1 += ok_v1
        correct_v2 += ok_v2
        if ok_v2 and not ok_v1:
            fixed.append((case, reply_v1, reply_v2))
        if ok_v1 and not ok_v2:
            broken.append((case, reply_v1, reply_v2))

    print(f"Prompt v1: {correct_v1}/{len(cases)} correct")
    print(f"Prompt v2: {correct_v2}/{len(cases)} correct")

    for label, group in [("Fixed by v2", fixed), ("Broken by v2", broken)]:
        print(f"\n{label}: {len(group)}")
        for case, reply_v1, reply_v2 in group:
            print(f"  [{case['id']}] {case['question']}")
            print(f"       v1: {reply_v1}")
            print(f"       v2: {reply_v2}")

    demo = [c for c in cases if c["demo"]]
    demo_v2 = sum(is_correct(c, answer(c["question"], PROMPT_V2)) for c in demo)
    print(f"\nThe ten demo questions under v2: {demo_v2}/{len(demo)} correct")


if __name__ == "__main__":
    main()
