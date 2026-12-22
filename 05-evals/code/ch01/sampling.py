"""A toy picture of why the same prompt can give different outputs.

This is not a language model. It is a hand-written table of "what might come
next and how likely", sampled the way a model samples its next token.

Run from the code/ folder:  python -m ch01.sampling
"""

from __future__ import annotations

import random
from collections import Counter

PROMPT = "You can return any item within"

# Made-up probabilities for the next few words, for illustration only.
NEXT: dict[str, float] = {
    "30 days of delivery.": 0.80,
    "thirty days.": 0.12,
    "a month of purchase.": 0.05,
    "14 days of delivery.": 0.03,
}


def sample(rng: random.Random) -> str:
    return rng.choices(list(NEXT), weights=list(NEXT.values()))[0]


def main() -> None:
    rng = random.Random(24)  # fixed seed so the printed output is repeatable
    print("Ten calls with the same prompt:")
    outputs = [sample(rng) for _ in range(10)]
    for i, out in enumerate(outputs, 1):
        print(f"  {i:>2}. {PROMPT} {out}")

    print("\nA thousand calls:")
    counts = Counter(sample(rng) for _ in range(1000))
    for text, n in counts.most_common():
        print(f"  {n:>4}  {text}")


if __name__ == "__main__":
    main()
