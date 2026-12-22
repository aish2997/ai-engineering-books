"""The chapter's retrieval and groundedness checks, done with Ragas.

Part 1 uses Ragas's ID-based retrieval metrics, which need no model and no
key, and compares them with the hand-written recall@5 and precision@5.
Part 2 uses the LLM-based Faithfulness metric; it runs only when
OPENAI_API_KEY is set, because it calls a judge model.

Requires: pip install ragas   (see ch09/requirements.txt)
"""

from __future__ import annotations

import asyncio
import os

from ragas.dataset_schema import SingleTurnSample
from ragas.metrics import IDBasedContextPrecision, IDBasedContextRecall

from ch09.corpus import answer_chunks, load_chunks, load_questions
from ch09.metrics import mean, precision_at_k, recall_at_k
from ch09.retrievers import ImprovedRetriever, KeywordRetriever


async def id_based(retriever) -> tuple[float, float]:
    recall_metric, precision_metric = IDBasedContextRecall(), IDBasedContextPrecision()
    recalls, precisions = [], []
    for case in load_questions():
        if not answer_chunks(case):
            continue
        sample = SingleTurnSample(
            retrieved_context_ids=retriever.search(case.input, 5),
            reference_context_ids=sorted(answer_chunks(case)),
        )
        recalls.append(await recall_metric.single_turn_ascore(sample))
        precisions.append(await precision_metric.single_turn_ascore(sample))
    return mean(recalls), mean(precisions)


def by_hand(retriever) -> tuple[float, float]:
    cases = [c for c in load_questions() if answer_chunks(c)]
    ranked = [retriever.search(c.input, 5) for c in cases]
    return (
        mean([recall_at_k(r, answer_chunks(c), 5) for r, c in zip(ranked, cases)]),
        mean([precision_at_k(r, answer_chunks(c), 5) for r, c in zip(ranked, cases)]),
    )


async def faithfulness_demo() -> None:
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory
    from ragas.metrics.collections import Faithfulness

    chunks = {c.id: c for c in load_chunks()}
    scorer = Faithfulness(llm=llm_factory("gpt-4o-mini", client=AsyncOpenAI()))
    result = await scorer.ascore(
        user_input="How did Nordwind's cloud revenue change year over year?",
        response=(
            "Nordwind's cloud revenue rose from $365 million a year ago to $412 million. "
            "That is an increase of 47% year over year."
        ),
        retrieved_contexts=[chunks["nw-02"].text, chunks["nw-01"].text],
    )
    print(f"Faithfulness: {result.value}")


async def main() -> None:
    chunks = load_chunks()
    print(f"{'retriever':<10}{'':<8}{'recall':>8}{'precision':>11}")
    for retriever in (KeywordRetriever(chunks), ImprovedRetriever(chunks)):
        ragas_recall, ragas_precision = await id_based(retriever)
        own_recall, own_precision = by_hand(retriever)
        print(f"{retriever.name:<10}{'ragas':<8}{ragas_recall:>8.2f}{ragas_precision:>11.2f}")
        print(f"{'':<10}{'by hand':<8}{own_recall:>8.2f}{own_precision:>11.2f}")
    if os.environ.get("OPENAI_API_KEY"):
        await faithfulness_demo()
    else:
        print("\nOPENAI_API_KEY not set: skipping the LLM-based Faithfulness metric.")


if __name__ == "__main__":
    asyncio.run(main())
