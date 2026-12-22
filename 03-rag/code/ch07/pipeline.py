"""Chapter 7: the whole RAG path in one file.

Load, chunk, index, retrieve, build the prompt, generate, cite. Every piece
comes from `ragkit`; this file only wires them together and adds the two
things a pipeline needs before anyone may trust it: a grader and a result
record that keeps what was retrieved next to what was answered.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, Sequence

from common import Model, get_model
from ragkit import (
    Answer, BM25Index, Chunk, Hit, VectorIndex, answer, chunk_corpus, is_relevant, load_corpus, reader_model,
)

DEPTH = 20  # how far down the ranking we look when diagnosing a failure
ABSTAIN = "I don't know."


class Index(Protocol):
    def search(self, query: str, k: int = 5) -> list[Hit]: ...


@dataclass
class Result:
    """Everything one question produced: the ranking, the prompt's sources, the answer."""

    question: dict[str, Any]
    ranked: list[Hit]  # the top DEPTH hits, for diagnosis
    answer: Answer  # built from the first k of them

    @property
    def rank(self) -> int | None:
        """Position of the first relevant chunk in the ranking, or None."""
        if not self.question["doc_id"]:
            return None
        return next((i for i, h in enumerate(self.ranked, start=1) if is_relevant(h.chunk, self.question)), None)


class Pipeline:
    """Retrieve the top `k` chunks, then ask the model to answer from them."""

    def __init__(self, index: Index, model: Model, k: int = 5) -> None:
        self.index, self.model, self.k = index, model, k

    def ask(self, question: str) -> Answer:
        hits = self.index.search(question, k=self.k)
        return answer(self.model, question, hits)

    def run(self, question: dict[str, Any]) -> Result:
        """Like `ask`, but keeps a deeper ranking so a failure can be explained."""
        ranked = self.index.search(question["question"], k=max(DEPTH, self.k))
        return Result(question, ranked, answer(self.model, question["question"], ranked[: self.k]))


def build(retriever: str = "keyword", k: int = 5, chunks: Sequence[Chunk] | None = None) -> Pipeline:
    """The chapter's baseline: shared chunking, one index, the offline reader."""
    chunks = list(chunks) if chunks is not None else chunk_corpus(load_corpus())
    index: Index = BM25Index(chunks) if retriever == "keyword" else VectorIndex(chunks)
    return Pipeline(index, get_model(reader_model()), k)


# --- grading ----------------------------------------------------------------


def abstained(text: str) -> bool:
    return text.strip().lower().startswith("i don't know")


def is_correct(question: dict[str, Any], text: str) -> bool:
    """Does the answer text contain the expected answer?

    An unanswerable question is right only if the model abstains. For the
    rest, every comma-separated part of the expected answer must appear:
    "Tessmar Pumpen, for SEK 640 million" needs both the name and the price.
    """
    if question["answer"] is None:
        return abstained(text)
    parts = [p.strip().removeprefix("for ") for p in question["answer"].split(", ")]
    return all(part.lower() in text.lower() for part in parts)


def supported(ans: Answer) -> bool:
    """Is the answer's text actually in a source it cites?

    A weak check, enough for a model that quotes: there must be a citation,
    every cited id must be one of the sources in the prompt, and the answer
    (without its citation) must appear in a cited source. Chapter 10 builds
    the real version.
    """
    by_id = {c.id: c for c in ans.chunks}
    if not ans.cited or any(cid not in by_id for cid in ans.cited):
        return False
    claim = ans.text.split("[")[0].strip()
    return any(claim in by_id[cid].text for cid in ans.cited)
