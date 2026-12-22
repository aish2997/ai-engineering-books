"""Exercise 4: keep only the rules that are almost never wrong, and put them first.

python -m ch12.solutions.ex4_rules_first
"""

from __future__ import annotations

import re

from ..compare import THRESHOLD, evaluate
from ..data import load_tickets, split
from ..routers import RULES, ClassifierRouter, HybridRouter, LLMRouter, Router, Routing, train_pipeline
from ..scripted_llm import make_model

MIN_PRECISION = 0.98
MIN_MATCHES = 10

# Narrower patterns, written after seeing how imprecise the broad ones are.
NARROW_RULES: list[tuple[str, str]] = [
    (r"do you (ship|deliver) to|how (long|much) (does|is) (standard|express)", "shipping_info"),
    (r"invoice|receipt|charged (twice|me)|paypal", "payment_billing"),
    (r"please cancel|cancel (my )?order", "cancel_or_change"),
    (r"warranty claim|under (the )?(12 month )?warranty", "warranty_claim"),
    (r"compatible with|work with a mac|battery life|waterproof", "product_question"),
]


def rule_precision(pattern: str, category: str, tickets: list[dict]) -> tuple[int, float]:
    """How often is this rule right, counting every ticket it matches?"""
    matched = [t for t in tickets if re.search(pattern, t["text"], re.IGNORECASE)]
    right = sum(t["label"] == category for t in matched)
    return len(matched), (right / len(matched) if matched else 0.0)


class RulesFirstRouter:
    def __init__(self, rules: list[tuple[str, str]], rest: Router) -> None:
        self.rules = [(re.compile(p, re.IGNORECASE), c) for p, c in rules]
        self.rest = rest

    def route(self, text: str) -> Routing:
        for pattern, category in self.rules:
            if pattern.search(text):
                return Routing(category, 1.0, "rules")
        return self.rest.route(text)


def main() -> None:
    train, _, test = split(load_tickets())
    kept = []
    for title, rules in (("broad rules from routers.py", RULES), ("narrow rules", NARROW_RULES)):
        print(f"precision of each rule on the training set, on its own ({title}):")
        for pattern, category in rules:
            n, precision = rule_precision(pattern, category, train)
            keep = precision >= MIN_PRECISION and n >= MIN_MATCHES
            kept += [(pattern, category)] if keep else []
            print(f"  {category:<17} matches {n:>3}  precision {precision:>4.0%}  {'keep' if keep else 'drop'}")

    classifier = ClassifierRouter(train_pipeline(train))
    hybrid = HybridRouter(classifier, LLMRouter(make_model()), THRESHOLD)
    for name, router in (("hybrid", hybrid), ("rules first, then hybrid", RulesFirstRouter(kept, hybrid))):
        result, routings = evaluate(name, router, test)
        by_rules = sum(r.source == "rules" for r in routings)
        print(f"{name:<25} accuracy {result.accuracy:.1%}  by rules {by_rules:>3}  llm calls {result.llm_share:.0%}")


if __name__ == "__main__":
    main()
