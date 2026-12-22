"""Run all 48 questions and measure at two points: retrieval and answer.

Run from code/:  python -m ch07.run_all
"""

from collections import defaultdict

from ragkit import load_questions

from .pipeline import Pipeline, Result, build, is_correct

KINDS = ["figure", "event", "paraphrase", "unanswerable"]


def run(pipeline: Pipeline) -> list[Result]:
    return [pipeline.run(q) for q in load_questions()]


def report(results: list[Result], k: int) -> None:
    by_kind: dict[str, list[Result]] = defaultdict(list)
    for r in results:
        by_kind[r.question["kind"]].append(r)
    print(f"{'kind':14s}{'questions':>10s}{'retrieved@' + str(k):>14s}{'answered right':>16s}")
    found_all = right_all = 0
    for kind in KINDS:
        rows = by_kind[kind]
        right = sum(is_correct(r.question, r.answer.text) for r in rows)
        right_all += right
        if kind == "unanswerable":
            print(f"{kind:14s}{len(rows):>10d}{'-':>14s}{right:>16d}")
            continue
        found = sum(1 for r in rows if r.rank and r.rank <= k)
        found_all += found
        print(f"{kind:14s}{len(rows):>10d}{found:>14d}{right:>16d}")
    answerable = sum(1 for r in results if r.question["doc_id"])
    print(f"{'all':14s}{len(results):>10d}{found_all:>14d}{right_all:>16d}")
    print(f"retrieval recall@{k}: {found_all}/{answerable} = {found_all / answerable:.2f}    "
          f"answer accuracy: {right_all}/{len(results)} = {right_all / len(results):.2f}")


def main() -> None:
    for retriever in ("keyword", "vector"):
        label = "keyword search (BM25)" if retriever == "keyword" else "vector search (toy embedder)"
        print(f"--- {label}, top 5 ---")
        pipeline = build(retriever, k=5)
        report(run(pipeline), pipeline.k)
        print()


if __name__ == "__main__":
    main()
