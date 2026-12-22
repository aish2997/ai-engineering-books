"""Exercise 2: implement top-k and compare it with top-p.

Top-k keeps a fixed number of tokens. Top-p keeps however many are needed to
reach a probability mass, so it keeps one token when the model is sure and
many when it is not.

Run from the code/ folder:  python -m ch01.solutions.ex2_top_k
"""

from ch01.sampler import TABLE, apply_top_p, show


def apply_top_k(probs: dict[str, float], k: int) -> dict[str, float]:
    kept = dict(sorted(probs.items(), key=lambda item: -item[1])[:k])
    total = sum(kept.values())
    return {token: p / total for token, p in kept.items()}


def main() -> None:
    for context in (" takes", " shipping", " over"):
        probs = TABLE[context]
        print(f"after {context!r}: {show(probs)}")
        print(f"   top_k 2  : {show(apply_top_k(probs, 2))}")
        print(f"   top_p 0.7: {show(apply_top_p(probs, 0.7))}")


if __name__ == "__main__":
    main()
