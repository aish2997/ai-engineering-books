"""A real embedding model behind the same interface as the toy one.

Needs the packages in ch03/requirements.txt, and a network connection the
first time (the model files are downloaded to the Hugging Face cache in your
home folder, not into this folder).

Run from the code/ folder:  python -m ch03.real_model
"""

from __future__ import annotations

import os
import time
from typing import Sequence

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")

from common.embed import ToyEmbedder, Vector
from ragkit import BM25Index, Hit, VectorIndex, chunk_corpus, load_corpus

from ch03.evaluate import answerable, evaluate, print_table

MINILM = "sentence-transformers/all-MiniLM-L6-v2"
BGE_SMALL = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PROMPT = "Represent this sentence for searching relevant passages: "  # from the model card


class STEmbedder:
    """A sentence-transformers model with the interface `VectorIndex` expects."""

    def __init__(self, name: str, query_prompt: str = "", truncate_dim: int | None = None) -> None:
        from sentence_transformers import SentenceTransformer

        self.name = name
        self.query_prompt = query_prompt
        self.model = SentenceTransformer(name, device="cpu", truncate_dim=truncate_dim)
        self.dim = int(self.model.get_embedding_dimension())

    def embed(self, texts: Sequence[str]) -> list[Vector]:
        """Embed passages. Vectors come back with length 1."""
        return self.model.encode(list(texts), normalize_embeddings=True).tolist()

    def embed_query(self, text: str) -> Vector:
        """Embed a query, with the model's query prompt in front if it has one."""
        return self.model.encode([text], prompt=self.query_prompt or None, normalize_embeddings=True)[0].tolist()


class PromptedIndex(VectorIndex):
    """`VectorIndex` for a model that embeds queries differently from passages."""

    def search(self, query: str, k: int = 5) -> list[Hit]:
        q = self.embedder.embed_query(query)  # type: ignore[attr-defined]
        scored = [Hit(c, sum(x * y for x, y in zip(q, v))) for c, v in zip(self.chunks, self.vectors)]
        return sorted(scored, key=lambda h: -h.score)[:k]


def main() -> None:
    chunks = chunk_corpus(load_corpus())
    questions = answerable()

    minilm = STEmbedder(MINILM)
    bge = STEmbedder(BGE_SMALL, query_prompt=BGE_QUERY_PROMPT)
    for embedder in (minilm, bge):
        print(f"{embedder.name}: {embedder.dim} dimensions, input limit {embedder.model.max_seq_length} tokens")

    started = time.perf_counter()
    minilm_index = VectorIndex(chunks, minilm)
    seconds = time.perf_counter() - started
    print(f"embedded {len(chunks)} chunks with MiniLM on a laptop CPU in {seconds:.1f} s\n")

    bge_index = VectorIndex(chunks, bge)
    print_table(
        [
            ("keyword (BM25)", evaluate(BM25Index(chunks), questions)),
            ("toy vectors, synonym list", evaluate(VectorIndex(chunks, ToyEmbedder()), questions)),
            ("all-MiniLM-L6-v2", evaluate(minilm_index, questions)),
            ("bge-small-en-v1.5, no prompt", evaluate(bge_index, questions)),
            ("bge-small-en-v1.5, query prompt", evaluate(PromptedIndex(chunks, bge), questions)),
        ]
    )

    question = "How much did Brenna sell in Q2 2025?"
    print(f"\n{question}")
    for name, index in [("toy", VectorIndex(chunks, ToyEmbedder())), ("bge-small", bge_index)]:
        print(f"  {name}:")
        for hit in index.search(question, k=5):
            mark = "  <-- the answer" if hit.chunk.id == "BREN-2025-Q2#highlights-1" else ""
            print(f"    {hit.score:.3f}  {hit.chunk.id}{mark}")


if __name__ == "__main__":
    main()
