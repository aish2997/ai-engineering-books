"""Kvartal's two-part question, answered by one search and then by the agent."""

from common import get_model
from ragkit import BM25Index, answer, chunk_corpus, load_corpus, reader_model

from .agent import run_agent
from .policy import search_model
from .tools import Library

QUESTION = "Which company's operating margin improved most over 2025, and what did its management say was the reason?"


def main() -> None:
    hits = BM25Index(chunk_corpus(load_corpus())).search(QUESTION, k=5)
    print("One search, top 5:")
    for hit in hits:
        print(f"  {hit.chunk.id}")
    print("Answer:", answer(get_model(reader_model()), QUESTION, hits).text)

    run = run_agent(get_model(search_model()), QUESTION, Library())
    print("\nAgent:")
    for step in run.trace:
        print("  ", step)
    print("Answer:", run.answer)
    print(f"{run.model_calls} model calls, {run.searches} searches, {run.opens} report opened, {run.tokens:,} tokens")


if __name__ == "__main__":
    main()
