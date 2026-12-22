"""Exercise 1: how temperature changes variety and correctness.

Run from the code/ folder:  python -m ch01.solutions.ex1_temperature_sweep
"""

import random
from collections import Counter

from ch01.sampler import generate

RUNS = 500


def main() -> None:
    print(f"{RUNS} runs per temperature (shop policy: 3-5 business days)")
    print(f"{'temperature':>11} {'distinct answers':>17} {'says 3-5':>9} {'most common answer'}")
    for temperature in (0.0, 0.3, 0.7, 1.0, 1.5, 2.0):
        rng = random.Random(3)
        answers = Counter(generate(rng, temperature=temperature)[0] for _ in range(RUNS))
        right = sum(count for text, count in answers.items() if "3-5" in text)
        top_text, top_count = answers.most_common(1)[0]
        print(f"{temperature:>11} {len(answers):>17} {right / RUNS:>9.0%} {top_text} ({top_count})")


if __name__ == "__main__":
    main()
