"""HyDE on three questions: one it helps and two it hurts.

Run from the code/ folder:  python -m ch09.hyde_demo
"""

from common import get_model
from ragkit import answer, reader_model

from .retrievers import Retrievers
from .search import score, shared_questions
from .steps import hypothetical


def main() -> None:
    r = Retrievers()
    reader = get_model(reader_model())
    questions = {q["id"]: q for q in shared_questions()}
    for qid in ("BREN-2025-Q3-event", "NORD-2025-Q1-gm", "BREN-2025-Q2-sales"):
        q = questions[qid]
        print(f"Q: {q['question']}   (answer: {q['answer']}, in {q['doc_id']})")
        print(f"   hypothetical: {hypothetical(r.m.hyde, q['question'])}")
        for name, retrieve in [("question", r.baseline), ("HyDE", r.hyde)]:
            hits = retrieve(q)
            print(f"   search by {name:9s} recall@5 {score(hits, q)[0]:.0f}  top 3: " + ", ".join(h.chunk.id.split('#')[0] + '/' + h.chunk.section for h in hits[:3]))
            print(f"      reader, given the top hit only: {answer(reader, q['question'], hits[:1]).text}")
        print()


if __name__ == "__main__":
    main()
