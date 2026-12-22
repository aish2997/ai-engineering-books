"""Exercise 1: a 12-turn conversation with automatic caching. What does a
healthy cache look like in the usage numbers, and what does one pause do?

Run from the code/ folder:  python -m ch08.solutions.ex1_conversation
"""

from ch08.cache_sim import Block, PromptCache, auto
from ch08.pricing import OPUS, Usage, cost


def conversation(gaps: list[int]) -> list[Usage]:
    cache, blocks, at, out = PromptCache(), [Block("tools and system prompt", 2_500)], 0, []
    for turn, gap in enumerate(gaps, start=1):
        at += gap
        blocks = blocks + [Block(f"user {turn}", 120)]
        out.append(cache.send(at, auto(blocks), output_tokens=250))
        blocks = blocks + [Block(f"assistant {turn}", 250)]
    return out


def show(title: str, usages: list[Usage]) -> None:
    print(title)
    print(f"  {'turn':>4}{'uncached':>10}{'written':>9}{'read':>8}")
    for turn, u in enumerate(usages, start=1):
        print(f"  {turn:>4}{u.input:>10,}{u.cache_write_5m:>9,}{u.cache_read:>8,}")
    total = sum(cost(u, OPUS) for u in usages)
    plain = sum(cost(Usage(input=u.prompt_tokens, output=u.output), OPUS) for u in usages)
    print(f"  cost ${total:.4f} against ${plain:.4f} uncached\n")


def main() -> None:
    show("Replies every 30 seconds", conversation([30] * 12))
    show("A 7-minute pause before turn 7", conversation([30] * 6 + [420] + [30] * 5))


if __name__ == "__main__":
    main()
