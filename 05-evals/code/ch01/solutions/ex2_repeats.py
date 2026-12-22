"""Exercise 2: run one case many times against a model that varies.

The "model" here gives the right return window 9 times in 10. One run tells
you little; the pass rate over many runs tells you what customers will see.

Run from the code/ folder:  python -m ch01.solutions.ex2_repeats
"""

import random

rng = random.Random(3)


def flaky_answer(question: str) -> str:
    days = rng.choices(["30 days", "14 days"], weights=[0.9, 0.1])[0]
    return f"You can return any item within {days} of delivery."


def is_correct(reply: str) -> bool:
    return "30 days" in reply


single = is_correct(flaky_answer("What is your return policy?"))
print(f"One run: {'correct' if single else 'wrong'}")

for n in [10, 100, 1000]:
    correct = sum(is_correct(flaky_answer("What is your return policy?")) for _ in range(n))
    print(f"{n:>5} runs: {correct}/{n} correct ({correct / n:.0%})")
