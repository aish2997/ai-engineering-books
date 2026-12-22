"""How far do hand-written rules get?  python -m ch12.rules_baseline"""

from __future__ import annotations

from collections import Counter

from .data import load_tickets, split
from .routers import RulesRouter


def main() -> None:
    _, _, test = split(load_tickets())
    router = RulesRouter()
    results = [(t, router.route(t["text"])) for t in test]
    correct = sum(r.category == t["label"] for t, r in results)
    unmatched = sum(r.confidence == 0.0 for _, r in results)
    print(f"rules on {len(test)} test tickets: {correct}/{len(test)} = {correct / len(test):.1%} correct")
    print(f"tickets no rule matched (sent to the default queue): {unmatched}")
    for kind in ("clear", "mixed", "vague"):
        subset = [(t, r) for t, r in results if t["kind"] == kind]
        right = sum(r.category == t["label"] for t, r in subset)
        print(f"  {kind:<6} {right:>3}/{len(subset):<3} = {right / len(subset):.0%}")
    wrong = Counter((t["label"], r.category) for t, r in results if r.category != t["label"])
    print("most common mistakes (true -> routed):")
    for (true, routed), n in wrong.most_common(4):
        print(f"  {true} -> {routed}: {n}")
    example = next(t for t, r in results if t["kind"] == "clear" and r.category != t["label"])
    print(f"example: {example['text']!r}")
    print(f"  true {example['label']}, rules said {router.route(example['text']).category}")


if __name__ == "__main__":
    main()
