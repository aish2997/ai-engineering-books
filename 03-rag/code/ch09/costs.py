"""What each technique adds per question: model calls, tokens and searches. Then a rewrite cache.

Run from the code/ folder:  python -m ch09.costs
"""

from __future__ import annotations

import random
from typing import Any

from common import Model, Reply

from .retrievers import Retrievers
from .search import shared_questions
from .steps import Models


class Metered:
    """Wraps a model and counts what goes through it."""

    def __init__(self, model: Model) -> None:
        self.model = model
        self.calls = self.input_tokens = self.output_tokens = 0

    def complete(self, prompt: str, system: str = "", max_tokens: int = 16000) -> Reply:
        reply = self.model.complete(prompt, system=system, max_tokens=max_tokens)
        self.calls += 1
        self.input_tokens += reply.input_tokens
        self.output_tokens += reply.output_tokens
        return reply


class Cached:
    """Wraps a model and remembers its replies, keyed on the system prompt and the normalised prompt.

    The system prompt is part of the key, so editing the instructions
    invalidates every stored reply, which is what you want.
    """

    def __init__(self, model: Model) -> None:
        self.model = model
        self.store: dict[tuple[str, str], Reply] = {}
        self.hits = self.misses = 0

    def complete(self, prompt: str, system: str = "", max_tokens: int = 16000) -> Reply:
        key = (system, " ".join(prompt.lower().split()))
        if key in self.store:
            self.hits += 1
            return self.store[key]
        self.misses += 1
        self.store[key] = self.model.complete(prompt, system=system, max_tokens=max_tokens)
        return self.store[key]


def metered_retrievers() -> tuple[Retrievers, list[Metered], list[int]]:
    models = Models()
    meters = []
    for name in ("rewriter", "expander", "hyde", "decomposer", "filters", "router"):
        meter = Metered(getattr(models, name))
        setattr(models, name, meter)
        meters.append(meter)
    r = Retrievers(models=models)
    searches = [0]
    plain_search = r.kv.search

    def counting_search(*args: Any, **kwargs: Any):
        searches[0] += 1
        return plain_search(*args, **kwargs)

    r.kv.search = counting_search  # type: ignore[method-assign]
    return r, meters, searches


def main() -> None:
    questions = shared_questions()
    print(f"Per question, averaged over the {len(questions)} shared questions")
    print(f"{'':26s}{'model calls':>12s}{'tokens in':>11s}{'tokens out':>11s}{'searches':>10s}")
    for name in ("baseline", "rewritten", "expanded", "hyde", "hyde_plus_question", "decomposed", "safe_filter", "combined"):
        r, meters, searches = metered_retrievers()
        for q in questions:
            getattr(r, name)(q)
        n = len(questions)
        print(f"{name:26s}{sum(m.calls for m in meters) / n:>12.1f}{sum(m.input_tokens for m in meters) / n:>11.0f}"
              f"{sum(m.output_tokens for m in meters) / n:>11.0f}{searches[0] / n:>10.1f}")

    # A day of traffic in which a few questions are asked far more often than the rest.
    rng = random.Random(9)
    weights = [1 / rank for rank in range(1, len(questions) + 1)]
    traffic = rng.choices(questions, weights=weights, k=400)
    models = Models()
    cache = Cached(models.rewriter)
    models.rewriter = cache  # type: ignore[assignment]
    r = Retrievers(models=models)
    for q in traffic:
        # Users do not type identically: vary the case and spacing a little.
        text = q["question"].lower() if rng.random() < 0.3 else q["question"] + " "
        r.rewritten({**q, "question": text})
    print(f"\nRewrite cache over {len(traffic)} requests: {cache.misses} model calls, {cache.hits} served from the cache "
          f"({cache.hits / len(traffic):.0%})")


if __name__ == "__main__":
    main()
