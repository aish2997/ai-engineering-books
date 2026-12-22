"""Latency and cost per question by stage, and the log record to keep.

Run from code/:  python -m ch07.cost_and_log

Token counts come from the pipeline (the offline model estimates four
characters per token). Every price and latency below is an illustrative
round figure chosen for the arithmetic, not a quote from a price list and
not a measurement.
"""

import hashlib
import json
from dataclasses import dataclass

from common import estimate_tokens
from ragkit import SYSTEM, build_prompt, load_questions

from .failures import classify
from .pipeline import Pipeline, Result, build

# Illustrative assumptions (US dollars per million tokens; milliseconds).
PRICE_EMBED = 0.10
PRICE_INPUT = 3.00
PRICE_OUTPUT = 15.00
MS_EMBED_QUERY = 30  # one small network call to an embedding API
MS_SEARCH = 15  # index lookup
MS_FIRST_TOKEN_BASE = 350  # model start-up, before it reads the prompt
MS_PER_1K_INPUT = 60  # reading the prompt
MS_PER_OUTPUT_TOKEN = 15  # writing the answer


@dataclass
class Stage:
    name: str
    ms: float
    dollars: float


def stages(question_tokens: int, input_tokens: int, output_tokens: int) -> list[Stage]:
    return [
        Stage("embed the question", MS_EMBED_QUERY, question_tokens * PRICE_EMBED / 1e6),
        Stage("search the index", MS_SEARCH, 0.0),
        Stage("model reads the prompt", MS_FIRST_TOKEN_BASE + input_tokens / 1000 * MS_PER_1K_INPUT,
              input_tokens * PRICE_INPUT / 1e6),
        Stage("model writes the answer", output_tokens * MS_PER_OUTPUT_TOKEN, output_tokens * PRICE_OUTPUT / 1e6),
    ]


def log_record(r: Result, pipeline: Pipeline, config: dict) -> dict:
    """One JSON-serialisable record per question: enough to replay and to diagnose."""
    prompt = build_prompt(r.answer.question, r.answer.chunks)
    return {
        "question_id": r.question["id"],
        "question": r.answer.question,
        "config": config,
        "retrieved": [{"rank": n, "chunk_id": h.chunk.id, "score": round(h.score, 3)}
                      for n, h in enumerate(r.ranked[: pipeline.k], start=1)],
        "prompt_sha256": hashlib.sha256((SYSTEM + prompt).encode()).hexdigest()[:16],
        "model": r.answer.reply.model,
        "input_tokens": r.answer.reply.input_tokens,
        "output_tokens": r.answer.reply.output_tokens,
        "stop_reason": r.answer.reply.stop_reason,
        "answer": r.answer.text,
        "cited": r.answer.cited,
        "cited_in_prompt": all(c in {x.id for x in r.answer.chunks} for c in r.answer.cited),
    }


def main() -> None:
    questions = load_questions()
    print("average per question, vector-search pipeline, illustrative prices and latencies")
    for k in (5, 20):
        pipeline = build("vector", k=k)
        results = [pipeline.run(q) for q in questions]
        n = len(results)
        q_tokens = sum(estimate_tokens(r.answer.question) for r in results) / n
        in_tokens = sum(r.answer.reply.input_tokens for r in results) / n
        out_tokens = sum(r.answer.reply.output_tokens for r in results) / n
        rows = stages(round(q_tokens), round(in_tokens), round(out_tokens))
        total_ms, total_usd = sum(s.ms for s in rows), sum(s.dollars for s in rows)
        print(f"\ntop {k}: {in_tokens:.0f} input tokens, {out_tokens:.0f} output tokens")
        print(f"  {'stage':26s}{'ms':>7s}{'share':>7s}{'dollars':>12s}{'share':>7s}")
        for s in rows:
            print(f"  {s.name:26s}{s.ms:>7.0f}{s.ms / total_ms:>7.0%}{s.dollars:>12.6f}{s.dollars / total_usd:>7.0%}")
        print(f"  {'total':26s}{total_ms:>7.0f}{'':7s}{total_usd:>12.6f}")
        print(f"  10,000 questions a day: ${total_usd * 10_000:,.2f} a day")

    pipeline = build("keyword", k=3)
    config = {"retriever": "bm25", "k": 3, "chunking": "sections, max_words=120", "index_built": "2026-12-13",
              "prompt_version": "v3"}
    q = next(q for q in questions if q["id"] == "NORD-2025-Q4-event")
    result = pipeline.run(q)
    record = log_record(result, pipeline, config)
    print("\nthe log record for one question:")
    print(json.dumps(record, indent=2, ensure_ascii=False))
    print("offline only (needs the labelled answer):", classify(result, pipeline.k))


if __name__ == "__main__":
    main()
