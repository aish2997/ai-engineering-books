"""Three versions of the answering prompt, ending at ragkit's `build_prompt`.

Run from code/:  python -m ch07.prompt_versions
"""

from typing import Sequence

from common import get_model
from ragkit import SYSTEM, BM25Index, Chunk, build_prompt, chunk_corpus, load_corpus, reader_model

QUESTION = "What was Brenna's gross margin in the third quarter of 2025?"


def prompt_v1(question: str, chunks: Sequence[Chunk]) -> str:
    """Question first, chunk texts pasted underneath. No labels, no rules."""
    return question + "\n\n" + "\n\n".join(c.text for c in chunks)


def prompt_v2(question: str, chunks: Sequence[Chunk]) -> str:
    """Numbered sources, question last. Citable, but the numbers mean nothing tomorrow."""
    parts = [f"[{n}] {c.text}" for n, c in enumerate(chunks, start=1)]
    return "\n\n".join(parts) + f"\n\nQuestion: {question}"


def prompt_v3(question: str, chunks: Sequence[Chunk]) -> str:
    """The shared version: stable ids and titles on every source, question last."""
    parts = []
    for chunk in chunks:
        parts.append(f'<source id="{chunk.id}" title="{chunk.title}">\n{chunk.text}\n</source>')
    parts.append(f"Question: {question}")
    return "\n\n".join(parts)


def main() -> None:
    chunks = chunk_corpus(load_corpus())
    top = [h.chunk for h in BM25Index(chunks).search(QUESTION, k=2)]
    for name, fn in [("v1", prompt_v1), ("v2", prompt_v2), ("v3", prompt_v3)]:
        print(f"===== {name} =====")
        print(fn(QUESTION, top))
        print()
    assert prompt_v3(QUESTION, top) == build_prompt(QUESTION, top)
    print("v3 is identical to ragkit.build_prompt")

    # What the system prompt's last sentence buys: the same reader, told
    # nothing about abstaining, fills the gap with something plausible.
    empty = build_prompt("What is Vintra Software's share price?", [])
    print("\nno sources, grounded reader:  ", get_model(reader_model()).complete(empty, system=SYSTEM).text)
    print("no sources, ungrounded reader:", get_model(reader_model(hallucinate=True)).complete(empty).text)


if __name__ == "__main__":
    main()
