"""Tool walkthrough: a real embedding model and a real cross-encoder, run locally.

Run from code/ (needs `pip install -r ch08/requirements.txt`; downloads two small models on first run):
    python -m ch08.real_models
"""

from __future__ import annotations

import time
from typing import Callable, Sequence

from sentence_transformers import CrossEncoder, SentenceTransformer

from common import Vector
from ragkit import BM25Index, Chunk, Hit, VectorIndex, chunk_corpus, load_corpus, searchable

from .fusion import HybridIndex
from .measure import HEADER, NOTE, evaluate
from .rerank import rerank
from .two_stage import KINDS, accuracy, print_classes

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"


class LocalEmbedder:
    """A sentence-transformers model behind the book's Embedder interface."""

    def __init__(self, name: str = EMBEDDING_MODEL) -> None:
        self.model = SentenceTransformer(name)
        self.dim = len(self.embed(["x"])[0])

    def embed(self, texts: Sequence[str]) -> list[Vector]:
        return self.model.encode(list(texts), normalize_embeddings=True).tolist()


class CrossEncoderScorer:
    """A cross-encoder behind the chapter's PairScorer interface."""

    def __init__(self, name: str = RERANK_MODEL, text: Callable[[Chunk], str] = searchable) -> None:
        self.model = CrossEncoder(name)
        self.text = text  # what the model reads for each chunk
        self.pairs_scored = 0
        self.seconds = 0.0

    def score(self, query: str, chunks: Sequence[Chunk]) -> list[float]:
        start = time.perf_counter()
        scores = self.model.predict([(query, self.text(c)) for c in chunks])
        self.seconds += time.perf_counter() - start
        self.pairs_scored += len(chunks)
        return [float(s) for s in scores]


def main() -> None:
    chunks = chunk_corpus(load_corpus())
    keyword, toy = BM25Index(chunks), VectorIndex(chunks)
    start = time.perf_counter()
    real = VectorIndex(chunks, LocalEmbedder())
    print(f"embedded {len(chunks)} chunks with {EMBEDDING_MODEL} ({real.embedder.dim} dimensions) "
          f"in {time.perf_counter() - start:.1f} s")
    hybrid_toy, hybrid_real = HybridIndex(keyword, toy), HybridIndex(keyword, real)
    scorer = CrossEncoderScorer()

    query = "How much did Brenna sell in Q4 2025?"
    by_id = {c.id: c for c in chunks}
    pair_ids = ["BREN-2025-Q4#highlights-1", "BREN-2025-Q1#highlights-1", "BREN-2025-Q4#outlook-1"]
    print(f"\ncross-encoder scores for: {query}")
    for cid, s in zip(pair_ids, scorer.score(query, [by_id[c] for c in pair_ids])):
        print(f"  {s:7.2f}  {cid}")
    scorer.pairs_scored, scorer.seconds = 0, 0.0

    print("\nfirst stage alone\n" + HEADER)
    firsts: dict[str, Callable[[str], Sequence[Hit]]] = {
        "keyword (BM25)": lambda q: keyword.search(q, k=50),
        "vector, toy embedder": lambda q: toy.search(q, k=50),
        "vector, all-MiniLM-L6-v2": lambda q: real.search(q, k=50),
        "hybrid RRF, keyword + toy": lambda q: hybrid_toy.search(q, k=50),
        "hybrid RRF, keyword + MiniLM": lambda q: hybrid_real.search(q, k=50),
    }
    for name, search in firsts.items():
        print(evaluate(name, search).row())

    print("\nsecond stage: cross-encoder over the first stage's top 20\n" + HEADER)
    seconds: dict[str, Callable[[str], Sequence[Hit]]] = {}
    for name, search in firsts.items():
        seconds[name] = lambda q, search=search: rerank(q, search(q), scorer, candidates=20)
        print(evaluate(f"{name} -> CE"[:34], seconds[name]).row())
    per_pair = scorer.seconds / scorer.pairs_scored * 1000
    print(NOTE)
    print(f"cross-encoder on this laptop's CPU: {per_pair:.1f} ms per pair, so about {per_pair * 20:.0f} ms for 20 candidates "
          f"and {per_pair * 50:.0f} ms for 50 (timings vary from run to run)")

    print("\ncandidates given to the cross-encoder (first stage: hybrid RRF, keyword + MiniLM)\n" + HEADER)
    for n in (10, 20, 50):
        print(evaluate(f"top {n} -> CE", lambda q: rerank(q, hybrid_real.search(q, k=50), scorer, candidates=n)).row())

    bare = CrossEncoderScorer(text=lambda c: c.text)
    print("\nthe same reranker shown only the chunk text, without the report title\n" + HEADER)
    print(evaluate("hybrid + MiniLM -> CE, no title", lambda q: rerank(q, hybrid_real.search(q, k=50), bare, candidates=20)).row())

    print("\nanswers right, offline reader (48 questions)")
    print(f"{'':40s}{'figure':>7s}{'event':>7s}{'paraph':>7s}{'unansw':>7s}{'total':>7s}")
    best = seconds["hybrid RRF, keyword + MiniLM"]
    for name, search, k in [
        ("keyword, top 5 (chapter 7 baseline)", firsts["keyword (BM25)"], 5),
        ("hybrid + MiniLM, top 5", firsts["hybrid RRF, keyword + MiniLM"], 5),
        ("hybrid + MiniLM -> CE, top 5", best, 5),
        ("hybrid + MiniLM -> CE, top 3", best, 3),
        ("hybrid + MiniLM -> CE, top 1", best, 1),
    ]:
        right = accuracy(search, k=k)
        print(f"{name:40s}" + "".join(f"{right[kind]:>7d}" for kind in KINDS) + f"{sum(right.values()):>7d}")

    print("\nwhere the wrong answers come from (chapter 7's failure classes, top 5)")
    print_classes({"keyword (chapter 7 baseline)": firsts["keyword (BM25)"], "hybrid + MiniLM -> CE": best})


if __name__ == "__main__":
    main()
