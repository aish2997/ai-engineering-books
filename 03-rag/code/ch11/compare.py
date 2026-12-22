"""One-shot retrieval against the search agent on the multi-hop questions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from common import get_model
from ragkit import BM25Index, Hit, answer, chunk_corpus, load_corpus, reader_model

from .agent import Run, run_agent
from .policy import search_model
from .tools import Library

QUESTIONS = Path(__file__).parent / "data" / "multihop.jsonl"
MODEL_SECONDS, TOOL_SECONDS = 2.0, 0.05  # illustrative latencies, not measurements


def load_multihop() -> list[dict[str, Any]]:
    return [json.loads(line) for line in QUESTIONS.read_text().splitlines() if line.strip()]


def is_right(text: str, expect: Sequence[str] | None) -> bool:
    """Every expected string appears; for a question with no answer, the reply must say so."""
    if expect is None:
        return "could not find" in text.lower() or "don't know" in text.lower()
    return all(e.lower() in text.lower() for e in expect)


def covered(hits: Sequence[Hit], needs: Sequence[Sequence[str]]) -> bool:
    """Did retrieval return every passage the answer rests on?"""
    def has(doc_id: str, section: str) -> bool:
        ok = ("Highlights", "Costs and margins") if section == "margin" else (section,)
        return any(h.chunk.doc_id == doc_id and h.chunk.section in ok for h in hits)
    return all(has(doc_id, section) for doc_id, section in needs)


def latency(run: Run) -> float:
    return run.model_calls * MODEL_SECONDS + (run.searches + run.opens) * TOOL_SECONDS


def main() -> None:
    questions = load_multihop()
    index = BM25Index(chunk_corpus(load_corpus()))
    reader, agent_model, library = get_model(reader_model()), get_model(search_model()), Library()

    print(f"{'':4} {'--- one search, top 5 ---':>27}   {'--------- agent ---------':>34}")
    print(f"{'id':4} {'passages':>9} {'right':>6} {'tokens':>7}   {'right':>6} {'searches':>9} {'opens':>6} {'calls':>6} {'tokens':>7}")
    totals = {"cov": 0, "one": 0, "one_tok": 0, "agent": 0, "searches": 0, "calls": 0, "agent_tok": 0, "seconds": 0.0}
    for q in questions:
        hits = index.search(q["question"], k=5)
        one = answer(reader, q["question"], hits)
        one_tokens = one.reply.input_tokens + one.reply.output_tokens
        cov = bool(q["needs"]) and covered(hits, q["needs"])
        run = run_agent(agent_model, q["question"], library)
        one_ok, agent_ok = is_right(one.text, q["expect"]), is_right(run.answer, q["expect"])
        need = f"{sum(covered(hits, [n]) for n in q['needs'])}/{len(q['needs'])}" if q["needs"] else "-"
        print(f"{q['id']:4} {need:>9} {'yes' if one_ok else 'no':>6} {one_tokens:>7,}   {'yes' if agent_ok else 'no':>6} "
              f"{run.searches:>9} {run.opens:>6} {run.model_calls:>6} {run.tokens:>7,}")
        for key, value in [("cov", cov), ("one", one_ok), ("one_tok", one_tokens), ("agent", agent_ok), ("searches", run.searches),
                           ("calls", run.model_calls), ("agent_tok", run.tokens), ("seconds", latency(run))]:
            totals[key] += value
    n = len(questions)
    print(f"\none search : {totals['one']}/{n} right, all needed passages in the top 5 for {totals['cov']}/{n - 1} answerable questions, "
          f"1 search, 1 model call, {totals['one_tok'] / n:,.0f} tokens and {MODEL_SECONDS + TOOL_SECONDS:.2f} s per question")
    print(f"agent      : {totals['agent']}/{n} right, {totals['searches'] / n:.1f} searches, {totals['calls'] / n:.1f} model calls, "
          f"{totals['agent_tok'] / n:,.0f} tokens and {totals['seconds'] / n:.2f} s per question")
    print(f"(latency assumes {MODEL_SECONDS:.0f} s per model call and {TOOL_SECONDS * 1000:.0f} ms per tool call: an illustration)")

    hits10 = [index.search(q["question"], k=10) for q in questions]
    print(f"one search, top 10: all needed passages for {sum(bool(q['needs']) and covered(h, q['needs']) for q, h in zip(questions, hits10))}/{n - 1}")


if __name__ == "__main__":
    main()
