"""Routing: send each message to report search, to SQL, or to no retrieval at all.

Run from the code/ folder:  python -m ch09.route_demo
"""

from .search import load_jsonl
from .steps import Models, route


def main() -> None:
    router = Models().router
    items = load_jsonl("routing.jsonl")
    right = 0
    for item in items:
        got = route(router, item["question"])
        right += got == item["route"]
        flag = "" if got == item["route"] else f"   <-- should be {item['route']}"
        print(f"{got:8s} {item['question']}{flag}")
    print(f"\n{right} of {len(items)} routed correctly")


if __name__ == "__main__":
    main()
