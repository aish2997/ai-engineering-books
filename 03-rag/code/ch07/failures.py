"""Classify every wrong answer by the first thing that broke.

Run from code/:  python -m ch07.failures
"""

from collections import Counter

from common import get_model
from ragkit import reader_model

from .pipeline import DEPTH, Pipeline, Result, abstained, build, is_correct, supported
from .run_all import run

CLASSES = [
    "not retrieved",
    "retrieved but ranked low",
    "retrieved but not used",
    "answered without support",
    "unanswerable but answered",
]


def classify(r: Result, k: int) -> str:
    """One label per result: "correct" or the first stage that failed."""
    if is_correct(r.question, r.answer.text):
        return "correct"
    if r.question["answer"] is None:
        return "unanswerable but answered"
    if r.rank is None:
        return "not retrieved"  # not in the top DEPTH at all
    if r.rank > k:
        return "retrieved but ranked low"  # found, but below the cut-off
    # From here on the right chunk was in the prompt, so retrieval did its job.
    if not abstained(r.answer.text) and not supported(r.answer):
        return "answered without support"
    return "retrieved but not used"


def show(results: list[Result], k: int, detail: bool = True) -> Counter[str]:
    labels = [classify(r, k) for r in results]
    counts = Counter(labels)
    print(f"correct: {counts['correct']} of {len(results)}")
    for name in CLASSES:
        print(f"  {name:28s}{counts[name]:>3d}")
    if detail:
        for name in CLASSES:
            rows = [r for r, label in zip(results, labels) if label == name]
            if not rows:
                continue
            print(f"\n{name} ({len(rows)})")
            for r in rows:
                rank = f"rank {r.rank}" if r.rank else ("no rank" if r.question["doc_id"] else "n/a")
                said = "abstained" if abstained(r.answer.text) else f"cited {r.answer.cited[0] if r.answer.cited else 'nothing'}"
                print(f"  {r.question['id']:20s} {rank:8s} {said}")
    return counts


def main() -> None:
    pipeline = build("keyword", k=5)
    print(f"keyword search, top {pipeline.k}; a chunk below rank {DEPTH} counts as not retrieved\n")
    show(run(pipeline), pipeline.k)

    # The offline reader can only quote, so it never answers without support.
    # A reader that is strict about evidence but was never told to abstain
    # shows what that class looks like.
    print("\n--- the same retrieval, with a reader that makes things up when unsure ---")
    loose = Pipeline(pipeline.index, get_model(reader_model(min_score=3.0, hallucinate=True)), k=5)
    show(run(loose), loose.k, detail=False)


if __name__ == "__main__":
    main()
