"""The three ways Kvartal's prototype fills the prompt, plus scoring.

Used by the other scripts in this folder. Retrieval here is the finished
keyword index from ragkit, used as a black box; chapter 2 builds it.
"""

from __future__ import annotations

from typing import Any, Sequence

from common import estimate_tokens
from ragkit import SYSTEM, Answer, BM25Index, Chunk, Doc, Hit, build_prompt, chunk_doc

INPUT_PRICE = 4.00  # US dollars per million input tokens, claude-opus-5-5, checked 13 December 2026


def nothing() -> list[Hit]:
    """Stage 1: the question alone."""
    return []


def paste(docs: Sequence[Doc]) -> list[Hit]:
    """Stage 2: whole reports, section by section, in file order."""
    return [Hit(chunk, 0.0) for doc in docs for chunk in chunk_doc(doc)]


def retrieve(index: BM25Index, question: str, k: int = 5) -> list[Hit]:
    """Stage 3: only the k sections that best match the question."""
    return index.search(question, k=k)


def prompt_tokens(question: str, chunks: Sequence[Chunk]) -> int:
    return estimate_tokens(SYSTEM) + estimate_tokens(build_prompt(question, chunks))


def dollars(tokens: float) -> float:
    return tokens * INPUT_PRICE / 1_000_000


def is_correct(result: Answer, question: dict[str, Any]) -> bool:
    """Right figure, citing the right report; or "I don't know" when there is no answer."""
    if question["answer"] is None:
        return result.text.startswith("I don't know")
    cites_right_report = any(source.startswith(question["doc_id"]) for source in result.cited)
    return question["answer"].lower() in result.text.lower() and cites_right_report
