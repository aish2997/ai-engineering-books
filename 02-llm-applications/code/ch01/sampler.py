"""A toy next-token sampler over a hand-written probability table.

There is no model here. `TABLE` plays the part of one: for each context it
gives the probabilities of the next token. A real model computes that table
on the fly, for any context, over a vocabulary of about 100,000 tokens. The
loop around it (pick a token, append it, ask again) is the same.

Run from the code/ folder:  python -m ch01.sampler
"""

from __future__ import annotations

import math
import random

END = "<end>"

# The question is fixed: "How long does standard shipping take?" asked with no
# shop policy in the prompt. The toy "context" is only the previous token.
TABLE: dict[str, dict[str, float]] = {
    "<start>": {"Standard": 1.0},
    "Standard": {" shipping": 1.0},
    " shipping": {" takes": 0.75, " usually": 0.25},
    " usually": {" takes": 1.0},
    " takes": {" 3": 0.55, " 5": 0.25, " about": 0.12, " 2": 0.08},
    " 3": {"-5": 1.0},
    " 5": {"-7": 1.0},
    " 2": {"-3": 1.0},
    "-3": {" business": 1.0},
    "-5": {" business": 1.0},
    "-7": {" business": 1.0},
    " business": {" days": 1.0},
    " days": {".": 0.70, ",": 0.30},
    " about": {" a": 1.0},
    " a": {" week": 1.0},
    " week": {".": 1.0},
    ",": {" and": 1.0},
    " and": {" is": 1.0},
    " is": {" free": 1.0},
    " free": {" on": 1.0},
    " on": {" orders": 1.0},
    " orders": {" over": 1.0},
    " over": {" $50": 0.60, " $35": 0.40},
    " $50": {".": 1.0},
    " $35": {".": 1.0},
    ".": {END: 1.0},
}


def apply_temperature(probs: dict[str, float], temperature: float) -> dict[str, float]:
    """Reshape a distribution. Below 1 sharpens it, above 1 flattens it."""
    if temperature == 0:  # the limit: all the probability on the most likely token
        best = max(probs, key=probs.get)
        return {token: float(token == best) for token in probs}
    scaled = {token: math.exp(math.log(p) / temperature) for token, p in probs.items() if p > 0}
    total = sum(scaled.values())
    return {token: value / total for token, value in scaled.items()}


def apply_top_p(probs: dict[str, float], top_p: float) -> dict[str, float]:
    """Keep the most likely tokens whose probabilities add up to top_p; drop the rest."""
    kept: dict[str, float] = {}
    running = 0.0
    for token, p in sorted(probs.items(), key=lambda item: -item[1]):
        if p == 0:
            break
        kept[token] = p
        running += p
        if running >= top_p:
            break
    total = sum(kept.values())
    return {token: p / total for token, p in kept.items()}


def sample_token(probs: dict[str, float], rng: random.Random) -> str:
    """Draw one token: a token with probability 0.25 is drawn a quarter of the time."""
    tokens = list(probs)
    return rng.choices(tokens, weights=[probs[t] for t in tokens])[0]


def generate(
    rng: random.Random,
    temperature: float = 1.0,
    top_p: float = 1.0,
    max_tokens: int = 40,
    table: dict[str, dict[str, float]] = TABLE,
) -> tuple[str, str]:
    """Generate one answer. Returns the text and why generation stopped."""
    context = "<start>"
    out: list[str] = []
    while len(out) < max_tokens:
        probs = apply_top_p(apply_temperature(table[context], temperature), top_p)
        token = sample_token(probs, rng)
        if token == END:
            return "".join(out), "end_turn"
        out.append(token)
        context = token  # a real model would see the whole text so far
    return "".join(out), "max_tokens"


def show(probs: dict[str, float]) -> str:
    return "  ".join(f"{token!r} {p:.2f}" for token, p in probs.items())


def main() -> None:
    after_takes = TABLE[" takes"]
    print("Next token after 'Standard shipping takes':")
    print("  as written      ", show(after_takes))
    for t in (0.5, 1.5, 0.0):
        print(f"  temperature {t:<4}", show(apply_temperature(after_takes, t)))
    print("  top_p 0.8       ", show(apply_top_p(after_takes, 0.8)))

    print("\nThree answers, temperature 1.0:")
    rng = random.Random(7)
    for _ in range(3):
        text, stop = generate(rng)
        print(f"  [{stop}] {text}")

    print("\nThree answers, temperature 0:")
    for _ in range(3):
        text, stop = generate(rng, temperature=0)
        print(f"  [{stop}] {text}")

    print("\nOne answer, temperature 1.0, max_tokens 6:")
    text, stop = generate(rng, max_tokens=6)
    print(f"  [{stop}] {text}")


if __name__ == "__main__":
    main()
