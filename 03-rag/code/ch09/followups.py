"""Follow-up questions: the raw message, the conversation glued on, and a model rewrite.

Run from the code/ folder:  python -m ch09.followups
"""

from .retrievers import Retrievers
from .search import load_jsonl, score
from .steps import rewrite


def main() -> None:
    r = Retrievers()
    items = load_jsonl("followups.jsonl")
    for item in items:
        if item["id"] not in ("f01", "f04", "f08"):
            continue
        print(f"{item['id']}  conversation: " + " / ".join(text for role, text in item["history"] if role == "user"))
        print(f"     follow-up:    {item['question']}")
        print(f"     wanted:       {item['doc_id']}, {item['section']}")
        for name, retrieve in [("raw", r.baseline), ("glued", r.with_history), ("rewritten", r.rewritten)]:
            hits = retrieve(item)
            top = hits[0].chunk.id if hits else "(nothing)"
            print(f"     {name:10s} top hit {top:36s} recall@5 {score(hits, item)[0]:.0f}")
        print(f"     rewrite:      {rewrite(r.m.rewriter, item['question'], item['history'])}\n")


if __name__ == "__main__":
    main()
