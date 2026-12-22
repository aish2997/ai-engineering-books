"""Filter extraction: what the model extracts, and a strict versus a safe way to apply it.

Run from the code/ folder:  python -m ch09.filters_demo
"""

from .retrievers import Retrievers
from .search import score, shared_questions
from .steps import extract_filters


def main() -> None:
    r = Retrievers()
    questions = {q["id"]: q for q in shared_questions()}
    for qid in ("KALD-2025-Q2-sales", "BREN-2025-Q4-staff", "NORD-2025-Q3-event", "VNTR-2025-Q3-event"):
        q = questions[qid]
        print(f"Q: {q['question']}   (in {q['doc_id']})")
        print(f"   extracted: {extract_filters(r.m.filters, q['question'])}")
        for name, retrieve in [("no filter", r.baseline), ("strict", r.strict_filter), ("safe", r.safe_filter)]:
            hits = retrieve(q)
            recall, rr = score(hits, q)
            print(f"   {name:10s} {len(hits)} hits, recall@5 {recall:.0f}, reciprocal rank {rr:.2f}")
        print(f"   safe filter used: {r.safe_where(q['question'])}\n")


if __name__ == "__main__":
    main()
