"""Kvartal's first prototype, three times: no context, five reports, one section.

Run from the code/ folder:  python -m ch01.prototype
"""

from __future__ import annotations

from common import get_model
from ragkit import BM25Index, Hit, answer, chunk_corpus, load_corpus, reader_model

from .stages import dollars, nothing, paste, prompt_tokens, retrieve

QUESTION = "What was Brenna's gross margin, in percent, in the third quarter of 2025?"
FOLLOW_UP = "What was Brenna's gross margin, in percent, in the first quarter of 2025?"


def show(label: str, question: str, hits: list[Hit], grounded: bool = True) -> None:
    # Without sources and without instructions to stay inside them, a model answers from memory.
    model = get_model(reader_model(hallucinate=not grounded))
    result = answer(model, question, hits)
    tokens = prompt_tokens(question, result.chunks)
    print(f"{label}")
    print(f"  sources in prompt: {len(hits):3d}   prompt tokens: {tokens:5,d}   input cost: ${dollars(tokens):.5f}")
    print(f"  answer: {result.text}")


def main() -> None:
    docs = load_corpus()
    index = BM25Index(chunk_corpus(docs))
    third_quarter = [d for d in docs if d.meta["quarter"] == "Q3"]

    print(f"Q: {QUESTION}   (the report says 24.2 percent)\n")
    show("1. no context", QUESTION, nothing(), grounded=False)
    show("2. the five third-quarter reports pasted in", QUESTION, paste(third_quarter))
    show("3. the one best-matching section", QUESTION, retrieve(index, QUESTION, k=1))

    print(f"\nQ: {FOLLOW_UP}   (the report says 24.1 percent)\n")
    show("2. the five third-quarter reports pasted in", FOLLOW_UP, paste(third_quarter))
    show("3. the one best-matching section", FOLLOW_UP, retrieve(index, FOLLOW_UP, k=1))


if __name__ == "__main__":
    main()
