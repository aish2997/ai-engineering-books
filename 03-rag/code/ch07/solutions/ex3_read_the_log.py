"""Exercise 3: what can you learn from the log alone, with no labelled answers?

Run from code/:  python -m ch07.solutions.ex3_read_the_log

Writes nothing to disk: the "log" is a list of the records the chapter's
`log_record` produces.
"""

from collections import Counter

from ragkit import load_questions

from ..cost_and_log import log_record
from ..pipeline import build


def main() -> None:
    pipeline = build("keyword", k=5)
    config = {"retriever": "bm25", "k": 5}
    log = [log_record(pipeline.run(q), pipeline, config) for q in load_questions()]

    cited_rank: Counter[str] = Counter()
    for rec in log:
        if not rec["cited"]:
            cited_rank["no citation"] += 1
            continue
        rank = next((h["rank"] for h in rec["retrieved"] if h["chunk_id"] == rec["cited"][0]), None)
        cited_rank[f"rank {rank}" if rank else "not in prompt"] += 1
    print("which retrieved source the answer cited:")
    for key in sorted(cited_rank):
        print(f"  {key:14s}{cited_rank[key]:>3d}")

    # A cheap production signal: the top two scores are nearly tied, so the ranking is a coin toss.
    close = [rec for rec in log if len(rec["retrieved"]) > 1
             and rec["retrieved"][1]["score"] >= 0.95 * rec["retrieved"][0]["score"]]
    print(f"\nquestions whose top two scores are within 5%: {len(close)} of {len(log)}")
    tokens = sorted(rec["input_tokens"] for rec in log)
    print(f"input tokens: median {tokens[len(tokens) // 2]}, max {tokens[-1]}")


if __name__ == "__main__":
    main()
