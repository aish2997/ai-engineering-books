"""Where the toy embedder breaks: pairs of texts and the similarity it gives them.

Run from the code/ folder:  python -m ch03.toy_limits
"""

from __future__ import annotations

from typing import Callable, Sequence

from common.embed import ToyEmbedder, Vector

# (what the pair tests, text a, text b, what a good embedder should say)
PAIRS = [
    ("synonym on the list", "How much did Brenna sell?", "Brenna's turnover for the quarter", "high"),
    ("synonym off the list", "production halted after the blaze", "a fire stopped casting for nineteen days", "high"),
    ("synonym off the list", "How many shops did Brenna shut?", "Brenna closed 12 stores", "high"),
    ("synonym off the list", "a walkout by dock workers", "the strike in the harbour", "high"),
    ("word order", "Nordholm acquired Tessmar", "Tessmar acquired Nordholm", "below 1"),
    ("negation", "turnover increased", "turnover did not increase", "low"),
    ("opposite meaning", "operating profit rose sharply", "operating profit fell sharply", "low"),
    ("different number", "gross margin was 38.5 percent", "gross margin was 24.1 percent", "below 1"),
    ("identifier", "order SE-48213-A", "order SE-48213-B", "low"),
    ("unrelated", "the wind farm opened in January", "the board proposed a dividend", "low"),
]

EmbedFn = Callable[[Sequence[str]], list[Vector]]


def dot(a: Vector, b: Vector) -> float:
    return sum(x * y for x, y in zip(a, b))


def report(name: str, embed: EmbedFn) -> None:
    print(name)
    print(f"  {'test':22s} {'want':8s} {'score':>6s}  pair")
    for test, a, b, want in PAIRS:
        va, vb = embed([a, b])
        print(f"  {test:22s} {want:8s} {dot(va, vb):6.2f}  {a!r} / {b!r}")


if __name__ == "__main__":
    report("ToyEmbedder (hashed words plus a synonym list)", ToyEmbedder().embed)
