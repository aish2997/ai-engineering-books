"""All 48 questions, four ways of filling the prompt.

Run from the code/ folder:  python -m ch01.compare
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Callable

from common import get_model
from ragkit import BM25Index, Hit, answer, chunk_corpus, is_relevant, load_corpus, load_questions, reader_model

from .stages import dollars, is_correct, nothing, paste, prompt_tokens, retrieve

KINDS = ["event", "figure", "paraphrase", "unanswerable"]


def run(label: str, context: Callable[[dict[str, Any]], list[Hit]], grounded: bool = True) -> None:
    model = get_model(reader_model(hallucinate=not grounded))
    right: Counter[str] = Counter()
    tokens = 0
    questions = load_questions()
    for q in questions:
        result = answer(model, q["question"], context(q))
        right[q["kind"]] += is_correct(result, q)
        tokens += prompt_tokens(q["question"], result.chunks)
    per_kind = "".join(f"{right[kind]:8d}" for kind in KINDS)
    mean = tokens / len(questions)
    print(f"{label:34s}{per_kind}{sum(right.values()):7d}{mean:9,.0f}{dollars(mean) * 1000:10.2f}")


def main() -> None:
    docs = load_corpus()
    chunks = chunk_corpus(docs)
    index = BM25Index(chunks)
    print(f"{'what goes in the prompt':34s}   event  figure   para.  unans.  right   tokens  $/1,000 q")
    print(f"{'  (number of questions)':34s}{20:8d}{10:8d}{15:8d}{3:8d}{48:7d}")
    run("nothing", lambda q: nothing(), grounded=False)
    run("all 20 reports", lambda q: paste(docs))
    run("top 5 sections by keyword search", lambda q: retrieve(index, q["question"], k=5))
    run("the section that holds the answer", lambda q: [Hit(c, 0.0) for c in chunks if q["doc_id"] and is_relevant(c, q)])


if __name__ == "__main__":
    main()
