"""Exercise 1: what goes wrong when you randomise by request instead of by user.

Run from the code/ folder:  python -m ch13.solutions.ex1_request_level
"""

from collections import defaultdict

from ch13.assign import assign
from ch13.simulate import EXPERIMENT, generate


def main() -> None:
    log = generate()
    seen: dict[str, set[str]] = defaultdict(set)
    for t in log:
        seen[t["user_id"]].add(assign(t["trace_id"], EXPERIMENT))  # the trace id as the unit
    repeat_users = [u for u in seen if sum(t["user_id"] == u for t in log) > 1]
    mixed = sum(len(seen[u]) == 2 for u in repeat_users)
    print(f"users with more than one question: {len(repeat_users)}")
    print(f"of those, saw BOTH pipelines under request-level assignment: {mixed} ({mixed / len(repeat_users):.0%})")
    print("Their follow-up behaviour now reflects a mix of the two systems, and a user who gets")
    print("a 1.8 s answer and then a 2.5 s answer experiences the product as inconsistent.")


if __name__ == "__main__":
    main()
