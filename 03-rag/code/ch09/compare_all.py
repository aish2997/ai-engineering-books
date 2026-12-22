"""Every technique against the baseline, on every question set.

Run from the code/ folder:  python -m ch09.compare_all
"""

from .retrievers import Retrievers
from .search import load_jsonl, shared_questions, table


def main() -> None:
    r = Retrievers()
    shared = shared_questions()
    print("Shared questions")
    print(table([
        ("baseline (BM25)", r.baseline),
        ("rewrite", r.rewritten),
        ("expansion (multi-query)", r.expanded),
        ("HyDE", r.hyde),
        ("HyDE + question", r.hyde_plus_question),
        ("decomposition", r.decomposed),
        ("filters, strict", r.strict_filter),
        ("filters, safe", r.safe_filter),
        ("combined", r.combined),
    ], shared, ["event", "figure", "paraphrase"]))

    extra = load_jsonl("followups.jsonl") + load_jsonl("messy.jsonl") + load_jsonl("comparisons.jsonl")
    print("\nThis chapter's sets")
    print(table([
        ("baseline (BM25)", r.baseline),
        ("history glued on", r.with_history),
        ("rewrite", r.rewritten),
        ("expansion (multi-query)", r.expanded),
        ("decomposition", r.decomposed),
        ("decomposition + expansion", r.decomposed_expanded),
        ("combined", r.combined),
    ], extra, ["follow-up", "messy", "comparison"]))


if __name__ == "__main__":
    main()
