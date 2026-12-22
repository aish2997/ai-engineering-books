"""Two-stage retrieval with the offline stand-in reranker, measured stage by stage.

Run from code/:  python -m ch08.two_stage
"""

from collections import Counter
from typing import Callable, Sequence

from common import get_model
from ragkit import BM25Index, Hit, VectorIndex, answer, chunk_corpus, load_corpus, load_questions, reader_model

from ch07.failures import classify
from ch07.pipeline import DEPTH, Result, is_correct

from .fusion import HybridIndex
from .measure import HEADER, NOTE, evaluate
from .rerank import OverlapScorer, model_rerank, rerank, scripted_reranker

KINDS = ["figure", "event", "paraphrase", "unanswerable"]


def accuracy(search: Callable[[str], Sequence[Hit]], k: int = 5) -> dict[str, int]:
    """Answers right by question kind, with the offline reader reading the top k."""
    model = get_model(reader_model())
    right = {kind: 0 for kind in KINDS}
    for q in load_questions():
        result = answer(model, q["question"], list(search(q["question"]))[:k])
        right[q["kind"]] += is_correct(q, result.text)
    return right


def failure_classes(search: Callable[[str], Sequence[Hit]], k: int = 5) -> Counter[str]:
    """Chapter 7's failure classes for a search function followed by the offline reader."""
    model = get_model(reader_model())
    counts: Counter[str] = Counter()
    for q in load_questions():
        ranked = list(search(q["question"]))[:DEPTH]
        counts[classify(Result(q, ranked, answer(model, q["question"], ranked[:k])), k)] += 1
    return counts


def print_classes(rows: dict[str, Callable[[str], Sequence[Hit]]]) -> None:
    print(f"{'':34s}{'right':>6s}{'not retr.':>10s}{'ranked low':>11s}{'not used':>9s}{'unansw.':>8s}")
    for name, search in rows.items():
        c = failure_classes(search)
        print(f"{name[:34]:34s}{c['correct']:>6d}{c['not retrieved']:>10d}{c['retrieved but ranked low']:>11d}"
              f"{c['retrieved but not used']:>9d}{c['unanswerable but answered']:>8d}")


def main() -> None:
    chunks = chunk_corpus(load_corpus())
    keyword, vector = BM25Index(chunks), VectorIndex(chunks)
    hybrid = HybridIndex(keyword, vector)  # RRF, k=60
    plain, ruled = OverlapScorer(), OverlapScorer(period_rule=True)

    print("stand-in reranker (word overlap, not a model) over the top 50 of each first stage\n")
    print(HEADER)
    stages: dict[str, Callable[[str], Sequence[Hit]]] = {
        "keyword": lambda q: keyword.search(q, k=50),
        "keyword -> overlap": lambda q: rerank(q, keyword.search(q, k=50), plain),
        "keyword -> overlap + period rule": lambda q: rerank(q, keyword.search(q, k=50), ruled),
        "hybrid RRF": lambda q: hybrid.search(q, k=50),
        "hybrid -> overlap": lambda q: rerank(q, hybrid.search(q, k=50), plain),
        "hybrid -> overlap + period rule": lambda q: rerank(q, hybrid.search(q, k=50), ruled),
    }
    for name, search in stages.items():
        print(evaluate(name, search).row())
    print(NOTE)

    print("\nhow many candidates to rerank (hybrid -> overlap + period rule)")
    print(f"{'candidates':>10s}{'R@candidates':>14s}{'R@5 after':>11s}{'MRR after':>11s}{'pairs scored per question':>27s}")
    for n in (5, 10, 20, 50, 120):
        ruled.pairs_scored = 0
        after = evaluate("", lambda q: rerank(q, hybrid_at(keyword, vector, n).search(q, k=n), ruled, candidates=n))
        pool_recall = pool_recall_at(keyword, vector, n)
        print(f"{n:>10d}{pool_recall:>14.2f}{after.recall[5]:>11.2f}{after.mrr:>11.2f}{ruled.pairs_scored / 45:>27.0f}")

    llm = get_model(scripted_reranker())
    print("\na language model as the reranker (scripted offline model, one call per question, 20 candidates)")
    print(HEADER)
    print(evaluate("hybrid -> model rerank", lambda q: model_rerank(llm, q, hybrid.search(q, k=20))).row())
    calls = llm.calls if hasattr(llm, "calls") else []
    if calls:
        tokens = sum(len(str(c["messages"][-1]["content"])) // 4 for c in calls) / len(calls)
        print(f"average rerank prompt: {tokens:.0f} tokens (the answering prompt with 5 sources is about 500)")

    print("\nanswers right, offline reader on the top 5 (48 questions)")
    print(f"{'':34s}{'figure':>7s}{'event':>7s}{'paraph':>7s}{'unansw':>7s}{'total':>7s}")
    for name in ("keyword", "hybrid RRF", "hybrid -> overlap", "hybrid -> overlap + period rule"):
        right = accuracy(stages[name])
        print(f"{name:34s}" + "".join(f"{right[kind]:>7d}" for kind in KINDS) + f"{sum(right.values()):>7d}")

    print("\nwhere the wrong answers come from (chapter 7's failure classes, top 5)")
    print_classes({name: stages[name] for name in ("keyword", "hybrid RRF", "hybrid -> overlap + period rule")})


def hybrid_at(keyword: BM25Index, vector: VectorIndex, depth: int) -> HybridIndex:
    return HybridIndex(keyword, vector, depth=max(depth, 50))


def pool_recall_at(keyword: BM25Index, vector: VectorIndex, n: int) -> float:
    from ragkit import recall_at_k

    from .measure import answerable

    index = hybrid_at(keyword, vector, n)
    questions = answerable()
    return sum(recall_at_k(index.search(q["question"], k=n), q, n) for q in questions) / len(questions)


if __name__ == "__main__":
    main()
