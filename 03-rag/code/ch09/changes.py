"""Which questions each technique helps and which it hurts, against the baseline.

Run from the code/ folder:  python -m ch09.changes
"""

from .retrievers import Retrievers
from .search import Question, Retriever, load_jsonl, score, shared_questions


def changes(base: Retriever, new: Retriever, questions: list[Question]) -> tuple[list[str], list[str]]:
    """Ids whose reciprocal rank went up, and ids whose reciprocal rank went down."""
    better, worse = [], []
    for q in questions:
        before, after = score(base(q), q)[1], score(new(q), q)[1]
        if after > before + 1e-9:
            better.append(q["id"])
        elif after < before - 1e-9:
            worse.append(q["id"])
    return better, worse


def main() -> None:
    r = Retrievers()
    questions = shared_questions() + load_jsonl("followups.jsonl") + load_jsonl("messy.jsonl") + load_jsonl("comparisons.jsonl")
    for name, retrieve in [("rewrite", r.rewritten), ("expansion", r.expanded), ("HyDE", r.hyde),
                           ("HyDE + question", r.hyde_plus_question), ("decomposition", r.decomposed),
                           ("filters, strict", r.strict_filter), ("filters, safe", r.safe_filter),
                           ("combined", r.combined)]:
        better, worse = changes(r.baseline, retrieve, questions)
        print(f"{name}: better on {len(better)}, worse on {len(worse)}, unchanged on {len(questions) - len(better) - len(worse)}")
        if worse:
            print("   worse:", ", ".join(worse))


if __name__ == "__main__":
    main()
