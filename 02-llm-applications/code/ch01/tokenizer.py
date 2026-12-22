"""A toy tokenizer, to show where tokens come from.

Real tokenizers are built the same way in outline: start from single
characters, then repeatedly merge the pair of neighbouring pieces that occurs
most often in a large body of text (byte-pair encoding). Frequent words end up
as one token; rare words are spelled out in several pieces.

Run from the code/ folder:  python -m ch01.tokenizer
"""

from __future__ import annotations

from collections import Counter

from common import estimate_tokens

# The "training text". A real tokenizer is trained on many gigabytes.
CORPUS = """
Standard shipping takes 3-5 business days and costs $4.99.
Shipping is free on orders over $50. Express shipping takes 1-2 business days.
Returns are accepted within 30 days of delivery. Refunds arrive within 5 business days.
Opened items have a 15% restocking fee. Unopened items are refunded in full.
Orders can be cancelled while the order status is processing.
The warranty covers defects for 12 months. Where is my order? When will my refund arrive?
How long does shipping take? Can I return an opened item? Is shipping free on my order?
"""


def split_words(text: str) -> list[str]:
    """Split into words, keeping the space in front of a word as part of it."""
    words, current = [], ""
    for ch in text:
        if ch in " \n":
            if current.strip():
                words.append(current)
            current = " "
        else:
            current += ch
    if current.strip():
        words.append(current)
    return words


def merge(pieces: list[str], pair: tuple[str, str]) -> list[str]:
    """Replace every occurrence of `pair` in `pieces` with the joined piece."""
    out, i = [], 0
    while i < len(pieces):
        if i + 1 < len(pieces) and (pieces[i], pieces[i + 1]) == pair:
            out.append(pieces[i] + pieces[i + 1])
            i += 2
        else:
            out.append(pieces[i])
            i += 1
    return out


def train(corpus: str, num_merges: int) -> list[tuple[str, str]]:
    """Learn `num_merges` merge rules, most frequent pair first."""
    words = Counter(split_words(corpus))
    split = {word: list(word) for word in words}  # every word starts as characters
    merges: list[tuple[str, str]] = []
    for _ in range(num_merges):
        pairs: Counter[tuple[str, str]] = Counter()
        for word, count in words.items():
            for pair in zip(split[word], split[word][1:]):
                pairs[pair] += count
        if not pairs:
            break
        # Ties are broken alphabetically so the result is the same on every run.
        best = min(pairs, key=lambda pair: (-pairs[pair], pair))
        merges.append(best)
        split = {word: merge(pieces, best) for word, pieces in split.items()}
    return merges


def encode(text: str, merges: list[tuple[str, str]]) -> list[str]:
    """Tokenise new text by applying the learned merges in the order they were learned."""
    tokens: list[str] = []
    for word in split_words(text):
        pieces = list(word)
        for pair in merges:
            pieces = merge(pieces, pair)
        tokens.extend(pieces)
    return tokens


def main() -> None:
    merges = train(CORPUS, num_merges=150)
    print("First 10 merges learned:", [a + b for a, b in merges[:10]])
    vocabulary = sorted({ch for ch in CORPUS if ch not in " \n"} | {" "} | {a + b for a, b in merges})
    print(f"Vocabulary size: {len(vocabulary)} pieces\n")

    samples = [
        "Standard shipping takes 3-5 business days.",
        "Is shipping free on my order?",
        "My order A-1001 has not arrived.",
        "Bezorging duurt 3-5 werkdagen.",
        "The Zephyrus X14 overheats.",
    ]
    print(f"{'chars':>5} {'tokens':>6} {'chars/4':>7}  text and its tokens")
    for text in samples:
        tokens = encode(text, merges)
        print(f"{len(text):>5} {len(tokens):>6} {estimate_tokens(text):>7}  {text}")
        print(f"{'':>21}  {' | '.join(tokens)}")


if __name__ == "__main__":
    main()
