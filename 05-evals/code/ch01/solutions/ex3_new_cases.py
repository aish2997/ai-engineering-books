"""Exercise 3: five new cases on a topic the 30 do not cover (payments).

The scripted Helpline has no canned reply for these, so it answers
"I'm not sure." and all five fail. That is the correct result: the eval now
shows a gap that the previous 30 cases could not show.

Run from the code/ folder:  python -m ch01.solutions.ex3_new_cases
"""

from ch01.demo_vs_eval import is_correct
from ch01.helpline import PROMPT_V1, answer

NEW_CASES = [
    {"id": "p1", "question": "Can I pay in instalments?", "must_contain": "instalments"},
    {"id": "p2", "question": "My card was charged twice. What do I do?", "must_contain": "duplicate"},
    {"id": "p3", "question": "Do you charge sales tax?", "must_contain": "tax"},
    {"id": "p4", "question": "Can I use two gift cards on one order?", "must_contain": "gift card"},
    {"id": "p5", "question": "When is my card charged, at order or at shipping?", "must_contain": "ships"},
]

correct = 0
for case in NEW_CASES:
    reply = answer(case["question"], PROMPT_V1)
    ok = is_correct(case, reply)
    correct += ok
    print(f"[{case['id']}] {'PASS' if ok else 'FAIL'}  {case['question']}  ->  {reply}")
print(f"\npayments: {correct}/{len(NEW_CASES)} correct")
