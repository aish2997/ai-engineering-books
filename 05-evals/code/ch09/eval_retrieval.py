"""Evaluate retrievers on the labelled questions, with no model involved."""

from __future__ import annotations

from typing import Callable

from ch09.corpus import answer_chunks, load_chunks, load_questions
from ch09.metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank
from ch09.retrievers import ImprovedRetriever, KeywordRetriever
from evalkit import Case, RunResult, Score, run_eval

K = 5


def recall_at_5(case: Case, ranked: list[str]) -> Score:
    value = recall_at_k(ranked, answer_chunks(case), K)
    missing = sorted(answer_chunks(case) - set(ranked[:K]))
    return Score("recall@5", value, f"missing {missing}" if missing else "")


def recall_at_1(case: Case, ranked: list[str]) -> Score:
    return Score("recall@1", recall_at_k(ranked, answer_chunks(case), 1))


def precision_at_5(case: Case, ranked: list[str]) -> Score:
    return Score("precision@5", precision_at_k(ranked, answer_chunks(case), K))


def mrr(case: Case, ranked: list[str]) -> Score:
    return Score("mrr", reciprocal_rank(ranked, answer_chunks(case)))


def ndcg_at_5(case: Case, ranked: list[str]) -> Score:
    return Score("ndcg@5", ndcg_at_k(ranked, case.expected["relevant"], K))


SCORERS = [recall_at_1, recall_at_5, precision_at_5, mrr, ndcg_at_5]


def evaluate(name: str, search: Callable[[str], list[str]], cases: list[Case]) -> RunResult:
    return run_eval(name, search, cases, SCORERS)


def print_table(runs: list[RunResult]) -> None:
    names = [s.__name__.replace("_at_", "@") for s in SCORERS]
    print(f"{'retriever':<18}" + "".join(f"{n:>13}" for n in names))
    for run in runs:
        print(f"{run.name:<18}" + "".join(f"{run.mean(n):>13.2f}" for n in names))


def print_by_tag(runs: list[RunResult], scorer: str = "recall@5") -> None:
    tags = ["prose", "table", "synonym", "multi_hop"]
    print(f"{scorer + ' by slice':<18}" + "".join(f"{t:>13}" for t in tags))
    for run in runs:
        print(f"{run.name:<18}" + "".join(f"{run.mean(scorer, t):>13.2f}" for t in tags))


def main() -> None:
    chunks = load_chunks()
    # Retrieval metrics need at least one chunk that should be found, so the
    # three no-answer questions are left out here and tested end to end.
    cases = [c for c in load_questions() if answer_chunks(c)]
    retrievers = [
        KeywordRetriever(chunks),
        KeywordRetriever(chunks, with_headings=True),
        ImprovedRetriever(chunks),
    ]
    runs = [evaluate(r.name, r.search, cases) for r in retrievers]

    print(f"{len(chunks)} chunks, {len(cases)} questions with labelled chunks\n")
    print_table(runs)
    print()
    print_by_tag(runs)

    baseline = runs[0]
    print("\nBaseline misses at k=5:")
    for result in baseline.failures("recall@5"):
        print(f"  {result.case.id} [{','.join(result.case.tags)}] {result.case.input}")
        print(f"      got {result.output}  {result.score('recall@5').reason}")


if __name__ == "__main__":
    main()
