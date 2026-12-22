"""Three things that change a vector: the input limit, shortening, and storage.

Run from the code/ folder:  python -m ch03.shorten
"""

from __future__ import annotations

from ragkit import VectorIndex, chunk_corpus, load_corpus

from ch03.evaluate import answerable, evaluate
from ch03.real_model import BGE_SMALL, MINILM, STEmbedder


def truncation_demo() -> None:
    """Text past the input limit does not change the vector at all."""
    embedder = STEmbedder(MINILM)
    limit = embedder.model.max_seq_length
    filler = "The outlook assumes no major change in exchange rates. " * 40
    tail_a = "The gross margin was 38.5 percent."
    tail_b = "A fire at the foundry stopped casting for nineteen days."
    tokens = len(embedder.model.tokenizer.tokenize(filler + tail_a)) + 2  # plus the start and end markers
    a, b = embedder.embed([filler + tail_a, filler + tail_b])
    same = max(abs(x - y) for x, y in zip(a, b)) < 1e-6
    print(f"input limit {limit} tokens; each test text is {tokens} tokens")
    print(f"two texts that differ only in their last sentence get the same vector: {same}")


def shortening_demo() -> None:
    """Keep the first n dimensions, re-normalise, and measure again."""
    chunks, questions = chunk_corpus(load_corpus()), answerable()
    print(f"\n{BGE_SMALL}, vectors cut to their first n dimensions")
    print(f"  {'dimensions':>10s} {'recall@5':>9s} {'MRR':>6s} {'bytes per vector':>17s}")
    for dim in (384, 256, 128, 64, 32):
        embedder = STEmbedder(BGE_SMALL, truncate_dim=dim)
        result = evaluate(VectorIndex(chunks, embedder), questions)["all"]
        print(f"  {dim:10d} {result[1]:9.2f} {result[2]:6.2f} {dim * 4:17,d}")


def storage_table() -> None:
    print("\nStorage for the vectors alone, 4-byte floats")
    sizes = (1_000_000, 10_000_000, 100_000_000)
    print(f"  {'dimensions':>10s}" + "".join(f"{n:>16,d}" for n in sizes))
    for dim in (384, 768, 1536, 3072):
        print(f"  {dim:10d}" + "".join(f"{n * dim * 4 / 1e9:13.1f} GB" for n in sizes))


if __name__ == "__main__":
    truncation_demo()
    shortening_demo()
    storage_table()
