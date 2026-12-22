"""Second-stage ranking: rescore a short candidate list with something slower and better.

`OverlapScorer` is an offline STAND-IN for a cross-encoder, not a model. It
scores a (question, passage) pair with the same notion of overlap the book's
offline reader uses, so the chapter's mechanics run anywhere. The real
cross-encoder is in `real_models.py`.
"""

from __future__ import annotations

import json
import re
from typing import Protocol, Sequence

from common import Message, Model, ScriptedModel, ToolSpec
from ragkit import Chunk, Hit, terms
from ragkit.core import _concepts  # the reader's term comparison: synonyms merged, plurals dropped

PERIODS = {"q1": "first", "q2": "second", "q3": "third", "q4": "fourth"}


class PairScorer(Protocol):
    """Anything that can say how well each passage answers the query."""

    def score(self, query: str, chunks: Sequence[Chunk]) -> list[float]: ...


class OverlapScorer:
    """Stand-in for a cross-encoder.

    One point for each concept the question shares with the passage text and
    half a point for each it shares with the report title. With
    `period_rule=True` it also knows that "Q2" in a question and "second
    quarter" in a title are the same thing, and counts a title match in full:
    one piece of cross-text knowledge of the kind a trained model has learned.
    """

    def __init__(self, period_rule: bool = False) -> None:
        self.period_rule = period_rule
        self.pairs_scored = 0

    def score_pair(self, query: str, chunk: Chunk) -> float:
        self.pairs_scored += 1
        q = _concepts(query)
        score = len(q & _concepts(chunk.text)) + 0.5 * len(q & _concepts(chunk.title))
        if self.period_rule:
            q_terms = set(terms(query))
            q_terms |= {PERIODS[t] for t in q_terms if t in PERIODS}
            score += len(q_terms & set(terms(chunk.title)))
        return score

    def score(self, query: str, chunks: Sequence[Chunk]) -> list[float]:
        return [self.score_pair(query, c) for c in chunks]


def rerank(query: str, hits: Sequence[Hit], scorer: PairScorer, candidates: int = 50) -> list[Hit]:
    """Rescore the first `candidates` hits and sort by the new score.

    Python's sort is stable, so candidates the scorer cannot tell apart keep
    their first-stage order.
    """
    pool = list(hits[:candidates])
    scores = scorer.score(query, [h.chunk for h in pool])
    return sorted((Hit(h.chunk, s) for h, s in zip(pool, scores)), key=lambda h: -h.score)


# --- a language model as the reranker ----------------------------------------

RERANK_SYSTEM = (
    "You rank passages by how well they answer a question. Reply with a JSON list of passage numbers, "
    "most relevant first. Include only passages that help answer the question."
)


def rerank_prompt(query: str, chunks: Sequence[Chunk]) -> str:
    parts = [f"[{n}] {c.title}\n{c.text}" for n, c in enumerate(chunks, start=1)]
    return "\n\n".join(parts) + f"\n\nQuestion: {query}"


def model_rerank(model: Model, query: str, hits: Sequence[Hit], candidates: int = 20) -> list[Hit]:
    """Listwise reranking: one call, the model returns an ordering.

    The reply is model output, so it is validated: numbers out of range and
    repeats are dropped, and passages the model left out keep their old order
    at the end.
    """
    pool = list(hits[:candidates])
    reply = model.complete(rerank_prompt(query, [h.chunk for h in pool]), system=RERANK_SYSTEM)
    try:
        order = json.loads(re.search(r"\[.*?\]", reply.text, re.S).group(0))  # type: ignore[union-attr]
    except (AttributeError, json.JSONDecodeError):
        return pool  # unusable reply: fall back to the first-stage order
    seen: list[int] = []
    for n in order:
        if isinstance(n, int) and 1 <= n <= len(pool) and n not in seen:
            seen.append(n)
    rest = [n for n in range(1, len(pool) + 1) if n not in seen]
    return [pool[n - 1] for n in seen + rest]


_PASSAGE = re.compile(r"\[(\d+)\] ([^\n]*)\n(.*?)(?=\n\n\[\d+\] |\n\nQuestion:)", re.S)


def scripted_reranker(name: str = "reranker") -> ScriptedModel:
    """Offline model for `model_rerank`: ranks with the stand-in scorer.

    Deliberately flawed in one realistic way: it returns only its top eight
    and always appends a passage number that does not exist.
    """
    scorer = OverlapScorer(period_rule=True)

    def policy(messages: Sequence[Message], system: str, tools: Sequence[ToolSpec]) -> str:
        prompt = str(messages[-1]["content"])
        query = prompt.rsplit("Question:", 1)[-1]
        scored = [(scorer.score_pair(query, Chunk("", "", title, "", text)), int(n))
                  for n, title, text in _PASSAGE.findall(prompt)]
        best = [n for _, n in sorted(scored, key=lambda pair: (-pair[0], pair[1]))[:8]]
        return json.dumps(best + [len(scored) + 7])

    return ScriptedModel(policy, name=name)
